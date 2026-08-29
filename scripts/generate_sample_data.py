from pathlib import Path

from mstrbtc.sample_data import write_sample_bundle

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    for output in write_sample_bundle(root):
        print(output)
