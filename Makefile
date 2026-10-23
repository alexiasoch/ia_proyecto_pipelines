PYTHON = ./venv/bin/python3

.PHONY: all setup clean split train validate

all: setup clean split train validate

setup:
	$(PYTHON) src/generate_or_fetch_data.py

clean:
	$(PYTHON) src/PedestrianCleaning.py

split:
	$(PYTHON) src/PedestrianSplit.py

train:
	$(PYTHON) src/PedestrianTrain.py

validate:
	$(PYTHON) src/PedestrianVal.py