#!/usr/bin/env python3
# train_sngp_full.py — SNGP "chuẩn Kepler" với RandomFeatureGaussianProcess (RFGP)
# - Dense backbone (+SpectralNorm optional)
# - Head: RandomFeatureGaussianProcess (default) hoặc fallback Gaussian head
# - Target transform: raw / log1p
# - Scale X, z-score y (report metrics ở thang gốc)
# - Save: .keras, scaler_x/y.pkl, report.json, history.json

import os, json, argparse, pickle
import numpy as np

# ---------- IO ----------
def load_data(path):
    d = pickle.load(open(path, "rb"))
    X = np.asarray(d["X"], dtype=np.float32)
    y = np.asarray(d["y"], dtype=np.float32).reshape(-1)
    return X, y

# ---------- TF / GPU ----------
def try_import_tf():
    try:
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        return tf
    except Exception:
        return None

def try_import_tfp():
    try:
        import tensorflow_probability as tfp
        return tfp
    except Exception:
        return None

def setup_gpu(tf, gpu_only=False, mixed_precision=False):
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpu_only and not gpus:
        raise SystemExit("❌ --gpu-only bật nhưng không phát hiện GPU.")
    if gpus:
        for g in gpus:
            try: tf.config.experimental.set_memory_growth(g, True)
            except: pass
        print(f"GPU detected: {len(gpus)}")
    else:
        print("No GPU found -> CPU.")
    if mixed_precision and gpus:
        try:
            from tensorflow.keras import mixed_precision as mp
            mp.set_global_policy("mixed_float16")
            print("Mixed precision: mixed_float16")
        except Exception as e:
            print("Cannot enable mixed precision:", e)

# ---------- Model ----------
def build_backbone(input_dim, tf, *, width=256, depth=3, dropout=0.1, use_sn=True):
    tfl = tf.keras.layers
    SN = None
    if use_sn:
        try:
            from tensorflow_addons.layers import SpectralNormalization
            SN = SpectralNormalization
        except Exception:
            print("⚠️  TFA (SpectralNormalization) không sẵn — tắt SN.")
            SN = None

    inp = tfl.Input(shape=(input_dim,), name="features")
    x = inp
    for i in range(depth):
        dense = tfl.Dense(width, name=f"dense_{i}")
        x = (SN(dense) if SN is not None else dense)(x)
        x = tfl.Activation("gelu")(x)
        if dropout and dropout > 0:
            x = tfl.Dropout(dropout)(x)
    return inp, x

def build_head_rfgp(x, tf, tfp, *, units=1, num_random_features=1024, normalize_input=True, name="rfgp"):
    """
    RandomFeatureGaussianProcess head (TFP).
    Trả về distribution đầu ra (event_shape=[units]).
    """
    tfpl = tfp.layers
    # Một số bản TFP yêu cầu tham số 'num_random_features'; các tham số khác là tuỳ phiên bản.
    layer = tfpl.RandomFeatureGaussianProcess(
        units=units,
        num_random_features=num_random_features,
        normalize_input=normalize_input,
        name=name,
    )
    return layer(x)  # returns tfd.Distribution

def build_head_gaussian(x, tf, tfp, name="gaussian_head"):
    """Fallback Gaussian head: Dense(2) → DistributionLambda(Normal(mean, scale))."""
    tfl = tf.keras.layers
    tfpl = tfp.layers
    params = tfl.Dense(2, name=f"{name}_params", dtype="float32")(x)

    def to_normal(t):
        mean = t[..., :1]
        log_var = t[..., 1:]
        log_var = tf.clip_by_value(log_var, -10.0, 10.0)
        var = tf.nn.softplus(log_var) + 1e-6
        scale = tf.sqrt(var)
        return tfp.distributions.Normal(loc=mean, scale=scale)

    return tfpl.DistributionLambda(to_normal, name=name)(params)

def build_model(input_dim, tf, tfp, *,
                head="rfgp",
                width=256, depth=3, dropout=0.1, use_sn=True,
                num_random_features=1024):
    inp, x = build_backbone(input_dim, tf, width=width, depth=depth, dropout=dropout, use_sn=use_sn)
    if head == "rfgp":
        try:
            out = build_head_rfgp(x, tf, tfp, units=1, num_random_features=num_random_features)
            return tf.keras.Model(inp, out, name="sngp_rfgp")
        except Exception as e:
            print(f"⚠️  Không thể khởi tạo RandomFeatureGaussianProcess ({e}). Fallback sang Gaussian head.")
            head = "gaussian"  # fall-through
    if head == "gaussian":
        out = build_head_gaussian(x, tf, tfp)
        return tf.keras.Model(inp, out, name="sngp_gaussian")
    raise ValueError(f"Unknown head: {head}")

# ---------- Train ----------
def train(
    X, y, *,
    out_model, out_report, out_hist, out_scaler_x, out_scaler_y,
    epochs=400, batch_size=128, lr=7e-4, val_split=0.2, seed=42,
    gpu_only=False, mixed_precision=False,
    head="rfgp", width=512, depth=4, dropout=0.1, use_sn=True,
    target="log", num_random_features=1024
):
    tf = try_import_tf()
    tfp = try_import_tfp()
    if tf is None or tfp is None:
        raise SystemExit("❌ Cần TensorFlow + TensorFlow Probability để chạy SNGP full.")

    setup_gpu(tf, gpu_only=gpu_only, mixed_precision=mixed_precision)
    tf.random.set_seed(seed); np.random.seed(seed)

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

    # Target transform
    if target == "log":
        y_work = np.log1p(np.maximum(0.0, y)).astype(np.float32)
    else:
        y_work = y.astype(np.float32)

    # Scale
    sx = StandardScaler(); Xs = sx.fit_transform(X).astype("float32")
    sy = StandardScaler(); ys = sy.fit_transform(y_work.reshape(-1,1)).astype("float32").reshape(-1)

    Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=val_split, random_state=seed)

    model = build_model(
        input_dim=Xs.shape[1], tf=tf, tfp=tfp,
        head=head, width=width, depth=depth, dropout=dropout, use_sn=use_sn,
        num_random_features=num_random_features
    )

    # Negative Log-Likelihood loss cho distribution output
    def nll(y_true, rv_y):
        # y_true shape (B,), cần (B,1) để match event_shape=[1]
        return -rv_y.log_prob(tf.expand_dims(y_true, -1))

    opt = tf.keras.optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=opt, loss=nll)

    cbs = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6),
    ]

    print(f"🔧 Training SNGP-FULL: head={head} width={width} depth={depth} dropout={dropout} "
          f"use_sn={use_sn} target={target} rff={num_random_features}")
    hist = model.fit(
        Xtr, ytr,
        validation_split=0.2,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=cbs,
        verbose=2,
    )

    # Predict → lấy mean ở không gian chuẩn hoá, inverse về thang gốc
    pred_z = model(Xte).mean().numpy().reshape(-1,1)
    pred_work = sy.inverse_transform(pred_z).reshape(-1)
    if target == "log":
        pred = np.expm1(pred_work)
        y_true = np.expm1(sy.inverse_transform(yte.reshape(-1,1)).reshape(-1))
    else:
        pred = pred_work
        y_true = sy.inverse_transform(yte.reshape(-1,1)).reshape(-1)

    report = {
        "backend": f"keras-sngp-full-{head}",
        "r2": float(__import__("sklearn.metrics").metrics.r2_score(y_true, pred)),
        "mae": float(np.mean(np.abs(pred - y_true))),
        "rmse": float(np.sqrt(np.mean((pred - y_true)**2))),
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
        "best_val_loss": float(np.min(hist.history["val_loss"])),
        "gpu": bool(tf.config.experimental.list_physical_devices('GPU')),
        "mixed_precision": bool(mixed_precision),
        "use_sn": bool(use_sn),
        "target": target,
        "num_random_features": int(num_random_features),
    }

    os.makedirs(os.path.dirname(out_model) or ".", exist_ok=True)
    model.save(out_model)
    pickle.dump(sx, open(out_scaler_x, "wb"))
    pickle.dump(sy, open(out_scaler_y, "wb"))
    json.dump({k:[float(v) for v in vals] for k,vals in hist.history.items()}, open(out_hist, "w"), indent=2)
    json.dump(report, open(out_report, "w"), indent=2)

    print("✅ Saved SNGP-FULL model ->", out_model)
    print("📊 Report ->", report)

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="artifacts/features_train.pkl")
    ap.add_argument("--out-model", default="artifacts/model_sngp_full.keras")
    ap.add_argument("--out-report", default="artifacts/train_report_sngp_full.json")
    ap.add_argument("--out-hist", default="artifacts/history_sngp_full.json")
    ap.add_argument("--out-scaler-x", default="artifacts/scaler_x_sngp_full.pkl")
    ap.add_argument("--out-scaler-y", default="artifacts/scaler_y_sngp_full.pkl")

    ap.add_argument("--epochs", type=int, default=450)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--val-split", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--gpu-only", action="store_true")
    ap.add_argument("--mixed-precision", action="store_true")

    # Kiến trúc
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--use-sn", dest="use_sn", action="store_true")
    ap.add_argument("--no-use-sn", dest="use_sn", action="store_false")
    ap.set_defaults(use_sn=True)

    # Head & RFF
    ap.add_argument("--head", choices=["rfgp","gaussian"], default="rfgp")
    ap.add_argument("--num-random-features", type=int, default=1024)

    # Target transform
    ap.add_argument("--target", choices=["raw","log"], default="log")

    args = ap.parse_args()

    X, y = load_data(args.feats)

    train(
        X, y,
        out_model=args.out_model,
        out_report=args.out_report,
        out_hist=args.out_hist,
        out_scaler_x=args.out_scaler_x,
        out_scaler_y=args.out_scaler_y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_split=args.val_split,
        seed=args.seed,
        gpu_only=args.gpu_only,
        mixed_precision=args.mixed_precision,
        head=args.head,
        width=args.width,
        depth=args.depth,
        dropout=args.dropout,
        use_sn=args.use_sn,
        target=args.target,
        num_random_features=args.num_random_features,
    )

if __name__ == "__main__":
    main()
