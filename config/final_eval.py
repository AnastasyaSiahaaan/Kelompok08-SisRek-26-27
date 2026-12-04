"""Frozen input paths and checksums for the W13 final evaluation."""

TRAINING_INTERACTIONS = "data/raw/interactions_train.csv"
ITEM_METADATA = "data/raw/items.csv"
TRAIN_USER_ACTIVITY = "data/supporting/user_activity_train.csv"

VALIDATION_PATHS = {
    "interactions": "data/supporting/interactions_validation_warm.csv",
    "evaluable_users": (
        "data/supporting/evaluable_users_validation_warm.csv"
    ),
    "candidates": "data/raw/candidate_items_warm.csv",
}

# Populate these three values only in W13 after the FinalTest package is opened.
FINAL_TEST_PATHS = {
    "interactions": "data/supporting/interactions_test_warm.csv",
    "evaluable_users": "data/supporting/evaluable_users_test_warm.csv",
    "candidates": "data/raw/candidate_items_warm.csv",  # pakai yang sudah ada, isinya identik
}

# The documented digest is the freeze manifest's original file hash.
# LF and CRLF digests allow line-ending normalization across checkouts.
FROZEN_INPUT_HASHES = {
    "data/raw/interactions_train.csv": {
        "documented_sha256": (
            "0ced9279cd038166e145e9aaee398ac179e7c8c4e2b3a37a09d272b055909629"
        ),
        "lf_sha256": (
            "27e2d435d98344769bea0f89f949418a6f269c51dcfefa9b59bbbe5910826313"
        ),
        "crlf_sha256": (
            "0ced9279cd038166e145e9aaee398ac179e7c8c4e2b3a37a09d272b055909629"
        ),
    },
    "data/supporting/interactions_validation_warm.csv": {
        "documented_sha256": (
            "188b8cc0f8a3c37a6349c9124f4ac03ac7a2c872f8dae3c96de96bfebf6df2ef"
        ),
        "lf_sha256": (
            "3a5023d3703007617874a20aabe1a6495bf0c2cb405e90dda8026fed3ddc1104"
        ),
        "crlf_sha256": (
            "188b8cc0f8a3c37a6349c9124f4ac03ac7a2c872f8dae3c96de96bfebf6df2ef"
        ),
    },
    "data/raw/candidate_items_warm.csv": {
        "documented_sha256": (
            "05f309f5c2f4693292e0a4eaba258b03454783af8f27b518d9087463430bb651"
        ),
        "lf_sha256": (
            "eeddfd1a11d8ecc1e76506f8c0f6c19c533ee4d4cbd80bb6629dd85993864153"
        ),
        "crlf_sha256": (
            "05f309f5c2f4693292e0a4eaba258b03454783af8f27b518d9087463430bb651"
        ),
    },
    "data/supporting/evaluable_users_validation_warm.csv": {
        "documented_sha256": (
            "eb5bc75767cec0f1794f9d93f05660bf010ed44b189c6c56eec132e1ba42499c"
        ),
        "lf_sha256": (
            "b7ef629e8f14463f852cc3cf3771393ab75e917a01f05a8ede66a90b0109f626"
        ),
        "crlf_sha256": (
            "eb5bc75767cec0f1794f9d93f05660bf010ed44b189c6c56eec132e1ba42499c"
        ),
    },
    "data/raw/items.csv": {
        "documented_sha256": (
            "18f0dfd34d8ab4eb4e9dfbe05ca63f843e6ea5cd2ace0f7d04ec3c18f35d83a7"
        ),
        "lf_sha256": (
            "982e625982545e9dc705fc1e7295dc86d4505b726917cdbab7d3833e0b674768"
        ),
        "crlf_sha256": (
            "18f0dfd34d8ab4eb4e9dfbe05ca63f843e6ea5cd2ace0f7d04ec3c18f35d83a7"
        ),
    },
}
