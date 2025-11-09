# Kepler Demo (PostgreSQL)

Reproduction of Kepler: Robust Learning for Faster Parametric Query Optimization.

## Pipeline
1) RCE: generate candidate plans
2) Collect execution latencies
3) Build plan cover
4) Extract features
5) Train model (SNGP/MLP/RF)
6) Dump predictions
7) Evaluate plan selection (speedup, regression, oracle)

## Run
python3 preprocess_features.py --cover artifacts/plan_cover.json --cands execution_data/candidate_plans
python3 train_sngp.py --feats artifacts/features_train.pkl --out-model artifacts/model_sngp.keras
python3 eval_plan_selection.py
