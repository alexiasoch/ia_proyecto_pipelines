PYTHON = ./venv/bin/python3
PIP = ./venv/bin/pip

.PHONY: all env setup clean-data split train validate test

all: env setup clean-data split train validate test

env:
	@test -d venv || python3 -m venv venv
	$(PIP) install -r requirements.txt

setup:
	$(PYTHON) src/generate_or_fetch_data.py

clean-data:
	$(PYTHON) src/PedestrianCleaning.py

split:
	$(PYTHON) src/PedestrianSplit.py

train:
	$(PYTHON) src/PedestrianTrain.py

validate:
	$(PYTHON) src/PedestrianVal.py

test:
	$(PYTHON) src/PedestrianTest.py
