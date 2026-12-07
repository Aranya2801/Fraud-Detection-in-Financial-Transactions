#!/usr/bin/env bash
# Downloads both datasets from Kaggle and checks them.
# Needs the Kaggle CLI (pip install kaggle) and an API token in ~/.kaggle/kaggle.json.
# If you already have the files, put them here by hand:
#   data/creditcard.csv
#   data/elliptic/elliptic_txs_{features,classes,edgelist}.csv
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/elliptic

if [ ! -f data/creditcard.csv ]; then
  kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip
fi

if [ ! -f data/elliptic/elliptic_txs_features.csv ]; then
  kaggle datasets download -d ellipticco/elliptic-data-set -p data/elliptic --unzip
  # the archive unpacks into a nested folder
  if [ -d data/elliptic/elliptic_bitcoin_dataset ]; then
    mv data/elliptic/elliptic_bitcoin_dataset/*.csv data/elliptic/
    rmdir data/elliptic/elliptic_bitcoin_dataset
  fi
fi

sha256sum -c <<'EOF'
76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89  data/creditcard.csv
fd7f83573443c9e302e371d3f110e3b6224160f5d1ed8a287757936127800ff0  data/elliptic/elliptic_txs_features.csv
EOF

python - <<'EOF'
import pandas as pd
cc = pd.read_csv("data/creditcard.csv", usecols=["Class"])
assert len(cc) == 284807 and cc.Class.sum() == 492, "unexpected credit card file"
cl = pd.read_csv("data/elliptic/elliptic_txs_classes.csv")
counts = cl["class"].astype(str).value_counts().to_dict()
assert counts == {"unknown": 157205, "2": 42019, "1": 4545}, counts
ed = pd.read_csv("data/elliptic/elliptic_txs_edgelist.csv")
assert len(ed) == 234355
print("data ok")
EOF
