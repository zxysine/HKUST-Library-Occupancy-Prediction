# Synthetic examples

Run the checks without observed Gate, Headcount, authorization or model artifacts:

    python prepare.py --check
    python scripts/final_test.py --synthetic

The second command generates a tiny synthetic occupancy round inside the executable and confirms that an 80-person prediction evaluated against a 100-person synthetic total produces a 20-person error. It does not write a result file.
