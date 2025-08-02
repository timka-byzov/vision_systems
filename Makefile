.PHONY: lint typecheck format

lint:
	@echo "Running flake8 linting..."
	@poetry run flake8 cct_cifar10/ monodepth/ road_segmentation/

typecheck:
	@echo "Running type checking with mypy..."
	@poetry run mypy cct_cifar10/ monodepth/ road_segmentation/

format:
	@echo "Formatting code with black..."
	@poetry run black cct_cifar10/ monodepth/ road_segmentation/