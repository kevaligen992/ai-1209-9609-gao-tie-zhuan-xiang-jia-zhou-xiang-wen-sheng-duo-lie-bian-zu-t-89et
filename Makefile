.PHONY: test demo bench fault-replay serve

PYTHONPATH := src

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m bogie_axle_grad.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) python3 -m bogie_axle_grad.cli bench --items 400

fault-replay:
	PYTHONPATH=$(PYTHONPATH) python3 -m bogie_axle_grad.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) python3 -m bogie_axle_grad.cli serve --host 0.0.0.0 --port 8000
