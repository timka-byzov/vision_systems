import torch
import torch.nn as nn
import torch.nn.functional as F

class CustomMultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.in_proj = nn.Linear(embed_dim, 3*embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm_coeff = self.head_dim ** 0.5
        self.attention_dropout = nn.Dropout(dropout)
        
    def forward(self, qkv):
        qkv_proj = self.in_proj(qkv)
        query, key, value = torch.split(qkv_proj, self.embed_dim, dim=-1)
        
        attention_outputs = []
        for i in range(self.num_heads):
            q_i = query[:, :, i * self.head_dim : (i + 1) * self.head_dim]
            k_i = key[:, :, i * self.head_dim : (i + 1) * self.head_dim]
            v_i = value[:, :, i * self.head_dim : (i + 1) * self.head_dim]
            
            attn_weights = torch.matmul(q_i, k_i.transpose(-2, -1)) / self.norm_coeff
            attn_weights = F.softmax(attn_weights, dim=-1)
            attn_weights = self.attention_dropout(attn_weights)
            
            attn_output = torch.matmul(attn_weights, v_i)
            attention_outputs.append(attn_output)
        
        concat_attention = torch.cat(attention_outputs, dim=-1)
        result = self.out_proj(concat_attention)
        return result

class TokenizerCCT(nn.Module):
    def __init__(self, kernel_size=3, stride=1, padding=1,
                 pooling_kernel_size=3, pooling_stride=2, pooling_padding=1,
                 n_input_channels=3, n_output_channels=64):
        super().__init__()
        self.tokenizer_layers = nn.Sequential(
            nn.Conv2d(n_input_channels, n_output_channels, kernel_size, stride, padding, bias=False),
            nn.ReLU(),
            nn.MaxPool2d(pooling_kernel_size, pooling_stride, pooling_padding)
        )
        self.flattener = nn.Flatten(2, 3)

    def forward(self, x):
        y = self.tokenizer_layers(x)
        y = self.flattener(y)
        y = y.transpose(-2, -1)
        return y

class SeqPooling(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.attention_pool = nn.Linear(embedding_dim, 1)
          
    def forward(self, x):
        w = self.attention_pool(x)
        w = F.softmax(w, dim=1)
        w = w.transpose(-2, -1)
        y = torch.matmul(w, x)
        y = y.squeeze(1)
        return y

def create_mlp(embedding_dim, mlp_size, dropout_rate):
    return nn.Sequential(
        nn.Linear(embedding_dim, mlp_size),
        nn.GELU(),
        nn.Dropout(dropout_rate),
        nn.Linear(mlp_size, embedding_dim),
        nn.Dropout(dropout_rate),
    )

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        binary_mask = (random_tensor < keep_prob).float()
        output = x * binary_mask / keep_prob
        return output

class TransformerEncoder(nn.Module):
    def __init__(self, embedding_dim, num_heads, mlp_size, dropout=0.1, attention_dropout=0.1,
                 drop_path_rate=0.1):
        super().__init__()
        self.attention_pre_norm = nn.LayerNorm(embedding_dim)
        self.attention = torch.nn.MultiheadAttention(
            embedding_dim, num_heads, dropout, batch_first=True
        )
        self.attention_output_dropout = nn.Dropout(dropout)
        self.mlp_pre_norm = nn.LayerNorm(embedding_dim)
        self.mlp = create_mlp(embedding_dim, mlp_size, dropout)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def forward(self, x):
        y = self.attention_pre_norm(x)
        attention = self.attention(y, y, y)[0]
        attention = self.attention_output_dropout(attention)
        x = x + self.drop_path(attention)
            
        y = self.mlp_pre_norm(x)
        y = self.mlp(y)
        x = x + self.drop_path(y)
        return x

class CompactConvTransformer3x1(nn.Module):
    def __init__(self, input_height, input_width, n_tokens, n_input_channels,
                 embedding_dim, num_layers, num_heads=4, num_classes=10,
                 mlp_ratio=2, dropout=0.1, attention_dropout=0.1, stochastic_depth=0.1):
        super().__init__()
        pooling_stride = 2
        self.tokenizer = TokenizerCCT(
            kernel_size=3, stride=1, padding=1, 
            pooling_kernel_size=3, pooling_stride=pooling_stride, pooling_padding=1,
            n_output_channels=embedding_dim
        )
        n_tokens = input_height // pooling_stride
        
        self.positional_embeddings = torch.nn.Parameter(
            torch.empty((1, n_tokens*n_tokens, embedding_dim)), requires_grad=True
        )
        torch.nn.init.trunc_normal_(self.positional_embeddings, std=0.2)
        
        mlp_size = int(embedding_dim * mlp_ratio)
        layers_drop_path_rate = [x.item() for x in torch.linspace(0, stochastic_depth, num_layers)]
        self.blocks = nn.Sequential(*[
            TransformerEncoder(
                embedding_dim, num_heads, mlp_size, 
                dropout=dropout, attention_dropout=attention_dropout,
                drop_path_rate=layers_drop_path_rate[i]
            ) 
            for i in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(embedding_dim)
        self.pool = SeqPooling(embedding_dim)
        self.fc = nn.Linear(embedding_dim, num_classes)
        
    def forward(self, x):
        patch_embeddings = self.tokenizer(x)
        x = patch_embeddings + self.positional_embeddings
        
        for block in self.blocks:
            x = block(x)
            
        x = self.norm(x)
        x = self.pool(x)
        x = self.fc(x)
        return x