"""
LightGBM ağaçlarının saf numpy/standart Python ile tahmini (canlı sistem
lightgbm'i IMPORT ETMEZ: torch ile aynı süreçte iki OpenMP kopyası yüklenir,
macOS'ta süreç çöker).

Dışa aktarma (tools/train_classifier.py, lightgbm'li alt süreçte):
    export_booster(booster) -> dict   # model metninden; JSON'a yazılır

Tahmin (her yerde, lightgbm'siz):
    model = TreeModel.load(path)
    model.predict_proba(X)             # (n, sınıf) softmax olasılıkları

Bölme kuralı LightGBM'in sayısal kararıyla aynıdır (tree.h NumericalDecision):
  - missing_type NaN değilse NaN değer 0.0 sayılır;
  - (missing_type Zero ve |x| <= 1e-35f) ya da (missing_type NaN ve x NaN)
    ise default_left yönüne gidilir;
  - aksi halde x <= eşik ise sol.
  Ayrıca LightGBM yoğun satırda |x| <= 1e-35f değerleri 0 yapar; burada da.
  (1e-35f float32 sabitidir: 1.0000000180025095e-35; double 1e-35 DEĞİL.)
Yalnızca sayısal bölmeli çok sınıflı (multiclass softmax) modeller desteklenir.

Model klasörü (results/models/<ad>/): load_model_dir() meta.json'daki
özellik sürümünü / features.py özetini / özellik listesini kontrol eder,
uyuşmazlıkta ModelMismatchError.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules import features as ft

FORMAT = "tree_model/1"
K_ZERO = float(np.float32(1e-35))  # LightGBM kZeroThreshold: float 1e-35f (double'a çevrilmiş hali)
MISSING = {"None": 0, "Zero": 1, "NaN": 2}


class ModelMismatchError(RuntimeError):
    """Kaydedilmiş model bu kodun özellik listesi/sürümüyle uyuşmuyor."""


# --- dışa aktarma ------------------------------------------------------------


def _parse_model_text(text: str) -> tuple:
    """LightGBM model metni -> (başlık, [ağaç sözlüğü]). Metin eşikleri tam
    hassasiyetle yazar (dump_model JSON'u son haneyi kaybedebiliyor)."""
    header, trees, current = {}, [], None
    for line in text.splitlines():
        if line.startswith("Tree="):
            current = {}
            trees.append(current)
            continue
        if line.startswith("end of trees"):
            break
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        (current if current is not None else header)[key] = value
    return header, trees


def _floats(value: str) -> list:
    return [float(v) for v in value.split()] if value else []


def _ints(value: str) -> list:
    return [int(v) for v in value.split()] if value else []


def export_booster(booster) -> dict:
    """LightGBM Booster -> JSON'a yazılabilir sözlük (model_to_string'den)."""
    header, raw_trees = _parse_model_text(booster.model_to_string())
    objective = header.get("objective", "")
    if not objective.startswith("multiclass ") or "average_output" in header:
        raise ValueError(f"yalnızca multiclass softmax destekleniyor: {objective!r}")
    k = int(header["num_tree_per_iteration"])
    trees = []
    for i, t in enumerate(raw_trees):
        if int(t.get("num_cat", "0")):
            raise ValueError("kategorik bölme desteklenmiyor")
        if t.get("is_linear", "0") != "0":
            raise ValueError("doğrusal ağaç desteklenmiyor")
        leaves = _floats(t["leaf_value"])
        if int(t["num_leaves"]) == 1:
            trees.append({"class": i % k, "root": ~0, "feature": [], "threshold": [], "default_left": [],
                          "missing": [], "left": [], "right": [], "leaf_value": leaves})
            continue
        decision = _ints(t["decision_type"])
        if any(d & 1 for d in decision):
            raise ValueError("kategorik bölme desteklenmiyor")
        trees.append(
            {
                "class": i % k,
                "root": 0,
                "feature": _ints(t["split_feature"]),
                "threshold": _floats(t["threshold"]),
                "default_left": [bool(d & 2) for d in decision],
                "missing": [(d >> 2) & 3 for d in decision],  # 0 None, 1 Zero, 2 NaN
                "left": _ints(t["left_child"]),  # < 0: ~yaprak
                "right": _ints(t["right_child"]),
                "leaf_value": leaves,
            }
        )
    return {"format": FORMAT, "num_class": int(header["num_class"]), "feature_names": header["feature_names"].split(),
            "trees": trees}


# --- tahmin ------------------------------------------------------------------


class TreeModel:
    """Tüm ağaçlar tek düz dizide: tahmin, ağaç başına Python döngüsü yerine
    (satır x ağaç) dizisi üzerinde derinlik kadar adım (canlıda tek satır
    ~300 ağaç: ağaç döngüsü 5-14 ms sürüyordu)."""

    def __init__(self, data: dict):
        if data.get("format") != FORMAT:
            raise ModelMismatchError(f"ağaç modeli biçimi {data.get('format')!r} != {FORMAT}")
        self.num_class = int(data["num_class"])
        self.feature_names = list(data["feature_names"])
        parts = {k: [] for k in ("feature", "threshold", "default_left", "missing", "left", "right", "leaf_value")}
        roots, classes = [], []
        n_nodes = n_leaves = 0

        def shift(child: int) -> int:  # iç düğüm: düz indeks; yaprak ~k: ~(düz yaprak indeksi)
            return child + n_nodes if child >= 0 else ~(~child + n_leaves)

        for t in data["trees"]:
            classes.append(int(t["class"]))
            roots.append(shift(int(t["root"])))
            for k in ("feature", "threshold", "default_left", "missing"):
                parts[k].extend(t[k])
            parts["left"].extend(shift(int(c)) for c in t["left"])
            parts["right"].extend(shift(int(c)) for c in t["right"])
            parts["leaf_value"].extend(t["leaf_value"])
            n_nodes += len(t["feature"])
            n_leaves += len(t["leaf_value"])
        self.feature = np.array(parts["feature"], dtype=np.int64)
        self.threshold = np.array(parts["threshold"], dtype=np.float64)
        self.default_left = np.array(parts["default_left"], dtype=bool)
        self.missing = np.array(parts["missing"], dtype=np.int64)
        self.left = np.array(parts["left"], dtype=np.int64)
        self.right = np.array(parts["right"], dtype=np.int64)
        self.leaf_value = np.array(parts["leaf_value"], dtype=np.float64)
        self.roots = np.array(roots, dtype=np.int64)
        self.tree_class = np.array(classes, dtype=np.int64)

    @classmethod
    def load(cls, path: Path) -> "TreeModel":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def raw_scores(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if X.shape[1] != len(self.feature_names):
            raise ValueError(f"{X.shape[1]} özellik verildi, model {len(self.feature_names)} bekliyor")
        X = np.where(np.abs(X) <= K_ZERO, 0.0, X)  # NaN korunur (karşılaştırma False)
        node = np.broadcast_to(self.roots, (len(X), len(self.roots))).copy()  # (satır, ağaç)
        r, t = np.nonzero(node >= 0)
        while len(r):
            n = node[r, t]
            x = X[r, self.feature[n]]
            m = self.missing[n]
            nan = np.isnan(x)
            x = np.where(nan & (m != MISSING["NaN"]), 0.0, x)
            to_default = ((m == MISSING["Zero"]) & (np.abs(x) <= K_ZERO)) | ((m == MISSING["NaN"]) & nan)
            go_left = np.where(to_default, self.default_left[n], x <= self.threshold[n])
            child = np.where(go_left, self.left[n], self.right[n])
            node[r, t] = child
            keep = child >= 0
            r, t = r[keep], t[keep]
        leaves = self.leaf_value[~node]  # (satır, ağaç)
        out = np.zeros((len(X), self.num_class))
        for c in range(self.num_class):  # sınıf başına, ağaç sırasıyla toplam
            out[:, c] = leaves[:, self.tree_class == c].sum(axis=1)
        return out

    def predict_proba(self, X) -> np.ndarray:
        raw = self.raw_scores(X)
        e = np.exp(raw - raw.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


# --- model klasörü -------------------------------------------------------------


def check_meta(meta: dict, model_dir: Path) -> None:
    """Özellik sürümü, features.py kaynak özeti ve özellik listeleri."""
    problems = []
    if meta.get("feature_version") != ft.FEATURE_VERSION:
        problems.append(f"feature_version {meta.get('feature_version')} != kod {ft.FEATURE_VERSION}")
    if meta.get("feature_signature") != ft.feature_signature():
        problems.append(
            f"modules/features.py değişmiş (model {meta.get('feature_signature')}, kod {ft.feature_signature()})"
        )
    for name in ("y3", "y5"):
        if list(meta.get("feature_sets", {}).get(name, [])) != list(ft.FEATURE_SETS[name]):
            problems.append(f"{name} özellik listesi farklı")
    for key, info in meta.get("models", {}).items():
        try:
            expected = list(ft.variant_features(info["set"], info.get("variant", "full"), meta.get("excluded_groups", ())))
        except ValueError as exc:
            problems.append(f"{key}: {exc}")
            continue
        if list(info.get("features", expected)) != expected:
            problems.append(f"{key}: özellik listesi farklı")
    if problems:
        raise ModelMismatchError(f"{model_dir}: model bu kodla kullanılamaz, yeniden eğitin: " + "; ".join(problems))


def read_meta(model_dir: Path) -> dict:
    path = Path(model_dir) / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"model bulunamadı: {path} (önce tools/train_classifier.py ile eğitin)")
    return json.loads(path.read_text(encoding="utf-8"))


def load_model_dir(model_dir: Path, feature_set: str, variant: str = "full", subset: str = "all") -> tuple:
    """(meta, {W: (TreeModel, eşik, özellik adları)}) -- canlı/replay için."""
    model_dir = Path(model_dir)
    meta = read_meta(model_dir)
    check_meta(meta, model_dir)
    models = {}
    for key, info in meta["models"].items():
        if (info["set"], info.get("variant", "full"), info.get("subset", "all")) != (feature_set, variant, subset):
            continue
        if "json" not in info:
            raise ModelMismatchError(f"{model_dir}: {key} için JSON ağaç modeli yok (yeniden eğitin)")
        model = TreeModel.load(model_dir / info["json"])
        if model.feature_names != list(info["features"]):
            raise ModelMismatchError(f"{info['json']}: ağaç modelinin özellik adları meta ile uyuşmuyor")
        models[float(info["window_ms"])] = (model, float(info["threshold"]), tuple(info["features"]))
    if not models:
        raise ModelMismatchError(f"{model_dir}: {feature_set}/{variant}/{subset} modeli yok")
    return meta, models


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Model klasörünü lightgbm'siz yükle ve özetle.")
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--set", default="y5")
    args = ap.parse_args()
    meta, models = load_model_dir(args.model_dir, args.set)
    for w, (model, thr, names) in sorted(models.items()):
        print(f"W{w:g}: {len(model.roots)} ağaç, {len(names)} özellik, eşik {thr:.3f}")
    print(meta.get("note", ""))


if __name__ == "__main__":
    main()
