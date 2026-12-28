"""Export a fitted final model to ONNX for production inference.

`export_model(final, out_dir, ...)` writes, for one model, into `out_dir`
(models/<run>/):

    model.onnx                  the model, *including* its fitted preprocessing
    preprocessing/<step>.onnx   each fitted preprocessing step on its own
    preprocessing/<step>.json   (clipper / imputer / scaler; none for LightGBM and
                                CatBoost, which handle missing values natively)
    metadata.json               everything needed to reproduce the training-time
                                processing at inference: target, feature columns
                                in input order, raw input columns, cleaning,
                                feature engineering, preprocessing steps, I/O
                                names and shapes, training data, LOSO scores,
                                software versions

What model.onnx contains
------------------------
* LightGBM, CatBoost   : the trees only (NaN is passed to the trees, as in training)
* Random Forest        : imputer (training medians + missing-value indicators) -> trees
* MLP                  : clipper -> imputer -> scaler -> network
* Two-stage            : LightGBM classifier + (clipper -> imputer -> scaler -> MLP)
                         for each of the sink / source regressors + routing
* GRU / LSTM           : the network only.  Each day is first preprocessed with
                         preprocessing/preprocessor.onnx (clipper -> imputer ->
                         scaler), then 30-day windows are built per tower
                         (`src.sequences.calendar_sequences`), then model.onnx is run.

The separate preprocessing files hold the same fitted parameters; they are saved
for inspection and reuse.  Do not apply them before a model.onnx that already
contains them (`metadata["preprocessing"]["embedded_in_model_onnx"]`).

"""
from __future__ import annotations

import datetime as _dt
import io
import json
import platform
import re
import tempfile
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
from onnx import TensorProto, compose, helper, numpy_helper

from .feature_engineering import PRECIPITATION_DEFINITION, required_raw_columns
from .preprocessing import DATA_PATH, DATE_COL, FLUXNET_MISSING, SITE_COL, TARGET, QuantileClipper

OPSET = 17                # default ONNX operator set
ML_OPSET = 3              # ai.onnx.ml operator set (tree ensembles with float64 thresholds)
IR_VERSION = 8
INPUT = "features"        # model input:  float64, one column per feature, NaN = missing
OUTPUT = "nee"            # model output: float32, g C m-2 d-1
TOLERANCE = 1e-3          # max |ONNX - Python| accepted by verify_export (g C m-2 d-1)
METADATA = "metadata.json"
DOUBLE, FLOAT = TensorProto.DOUBLE, TensorProto.FLOAT

# Where each raw input column comes from (README, "Training dataset", step 3).
_S2_INDICES = ["ndvi", "evi", "evi2", "tcg", "tcw", "ndmi", "savi", "mcari2", "ndyi", "gari", "lswi",
               "dvi", "fcvi", "nbr", "ndre1", "ndre2", "ndre3", "mtci", "msavi2", "ndwi", "ci_green",
               "ci_re1", "ci_re2", "ci_re3", "green_nir", "nir_swir2", "blue_green", "swir2_nir", "gndvi"]
DATA_SOURCES = {
    "request (tower and date)": [SITE_COL, "year", "month", "day", "latitude"],
    "ERA5-Land hourly (ECMWF/ERA5_LAND/HOURLY)": [
        "temperature_2m", "dewpoint_temperature_2m", "u_component_of_wind_10m", "v_component_of_wind_10m",
        "surface_solar_radiation_downwards", "surface_sensible_heat_flux", "total_precipitation",
        "evaporation_from_bare_soil", "volumetric_soil_water_layer_1",
        "leaf_area_index_high_vegetation", "leaf_area_index_low_vegetation"],
    "Sentinel-2 L2A (COPERNICUS/S2_SR_HARMONIZED) and indices": [
        *(f"b{i}" for i in range(1, 13) if i != 10), "b8a", *_S2_INDICES],
    "Sentinel-1 GRD (COPERNICUS/S1_GRD)": ["vv", "vh"],
    "MODIS LST (MODIS/061/MOD21C1)": ["lst_day", "lst_night"],
    "MODIS PAR (MODIS/062/MCD18C2)": ["gmt_0900_par", "gmt_1200_par", "gmt_1500_par", "gmt_2100_par"],
    "GLDAS-2.1 Noah (NASA/GLDAS/V021/NOAH/G025/T3H)": [
        "soilmoi0_10cm_inst", "soilmoi40_100cm_inst", "wind_f_inst"],
    "SRTM (CGIAR/SRTM90_V4), as in the API": ["elevation"],
}


def data_sources(columns: list[str]) -> dict[str, list[str]]:
    """Group raw input columns by the data source they are extracted from."""
    where = {c: src for src, cols in DATA_SOURCES.items() for c in cols}
    unknown = [c for c in columns if c not in where]
    if unknown:
        raise ValueError(f"no data source known for raw columns {unknown}: add them to DATA_SOURCES")
    out: dict[str, list[str]] = {}
    for c in columns:
        out.setdefault(where[c], []).append(c)
    return out


def _tensor(name, values, dtype=np.float64):
    return numpy_helper.from_array(np.asarray(values, dtype), name)


def _io(name, shape, elem=FLOAT):
    return helper.make_tensor_value_info(name, elem, shape)


def _finish(graph_nodes, name, inputs, outputs, inits, opsets):
    """Topologically sort the nodes, build and check the model."""
    known = {i.name for i in inputs} | {t.name for t in inits} | {""}
    todo, nodes = list(graph_nodes), []
    while todo:
        ready = [n for n in todo if all(i in known for i in n.input)]
        if not ready:
            raise ValueError(f"graph {name} has unresolved inputs: "
                             f"{sorted({i for n in todo for i in n.input} - known)[:5]}")
        for n in ready:
            nodes.append(n)
            known.update(n.output)
        todo = [n for n in todo if n not in ready]
    g = helper.make_graph(nodes, name, inputs, outputs, inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid(d, v) for d, v in opsets.items()],
                          producer_name="nee-export")
    m.ir_version = IR_VERSION
    onnx.checker.check_model(m, full_check=True)
    return m


# ---------------------------------------------------------------------------
# preprocessing steps as ONNX graphs (built from the fitted parameters, float64)
# ---------------------------------------------------------------------------
def _clip_nodes(step, x, p):
    """QuantileClipper: clip to the training quantiles; NaN stays NaN."""
    lo = np.where(np.isnan(step.low_), -np.inf, step.low_)
    hi = np.where(np.isnan(step.high_), np.inf, step.high_)
    nodes = [helper.make_node("Max", [x, p + "low"], [p + "a"]),
             helper.make_node("Min", [p + "a", p + "high"], [p + "b"]),
             helper.make_node("IsNaN", [x], [p + "isnan"]),
             helper.make_node("Where", [p + "isnan", x, p + "b"], [p + "out"])]
    params = {"type": "QuantileClipper", "q_low": step.q_low, "q_high": step.q_high,
              "low": lo.tolist(), "high": hi.tolist()}
    return nodes, [_tensor(p + "low", lo), _tensor(p + "high", hi)], p + "out", len(lo), params


def _impute_nodes(step, x, p):
    """SimpleImputer(add_indicator=True): NaN -> training statistic, then 0/1
    indicator columns for the features that had missing values in training."""
    stats = np.nan_to_num(np.asarray(step.statistics_, float), nan=0.0)  # keep_empty_features -> 0
    ind = (list(map(int, step.indicator_.features_))
           if getattr(step, "indicator_", None) is not None else [])
    nodes = [helper.make_node("IsNaN", [x], [p + "isnan"]),
             helper.make_node("Where", [p + "isnan", p + "stats", x], [p + "filled"])]
    inits = [_tensor(p + "stats", stats)]
    out = p + "filled"
    if ind:
        nodes += [helper.make_node("Cast", [p + "isnan"], [p + "isnan_d"], to=DOUBLE),
                  helper.make_node("Gather", [p + "isnan_d", p + "ind_idx"], [p + "ind"], axis=1),
                  helper.make_node("Concat", [p + "filled", p + "ind"], [p + "out"], axis=1)]
        inits.append(_tensor(p + "ind_idx", ind, np.int64))
        out = p + "out"
    params = {"type": "SimpleImputer", "strategy": step.strategy, "statistics": stats.tolist(),
              "indicator_feature_index": ind}
    return nodes, inits, out, len(stats) + len(ind), params


def _scale_nodes(step, x, p):
    """StandardScaler: (x - mean) / scale."""
    mean, scale = np.asarray(step.mean_, float), np.asarray(step.scale_, float)
    nodes = [helper.make_node("Sub", [x, p + "mean"], [p + "a"]),
             helper.make_node("Div", [p + "a", p + "scale"], [p + "out"])]
    params = {"type": "StandardScaler", "mean": mean.tolist(), "scale": scale.tolist()}
    return nodes, [_tensor(p + "mean", mean), _tensor(p + "scale", scale)], p + "out", len(mean), params


def _step_kind(step):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    if isinstance(step, QuantileClipper):
        return "clipper", _clip_nodes
    if isinstance(step, SimpleImputer):
        return "imputer", _impute_nodes
    if isinstance(step, StandardScaler):
        return "scaler", _scale_nodes
    raise NotImplementedError(f"no ONNX export for preprocessing step {type(step).__name__} "
                              "(supported: QuantileClipper, SimpleImputer, StandardScaler)")


def _simple_model(nodes, inits, in_name, n_in, out_name, n_out, name):
    return _finish(nodes, name, [_io(in_name, [None, n_in], DOUBLE)],
                   [_io(out_name, [None, n_out], DOUBLE)], inits, {"": OPSET})


def preprocessing_models(pipeline, columns: list[str]):
    """Fitted sklearn preprocessing Pipeline -> (combined ONNX model or None,
    [per-step dicts with ONNX model + parameters], output column names).
    All models: float64 in, float64 out."""
    steps = [(n, s) for n, s in getattr(pipeline, "steps", []) if s != "passthrough"]
    if not steps:
        return None, [], list(columns)
    names, n, all_nodes, all_inits, x = list(columns), len(columns), [], [], INPUT
    infos = []
    for i, (sk_name, step) in enumerate(steps):
        kind, fn = _step_kind(step)
        nodes, inits, out, n_out, params = fn(step, x, f"{kind}/")
        solo_nodes, solo_inits, solo_out, _, _ = fn(step, "x", f"{kind}/")
        solo = _simple_model(solo_nodes + [helper.make_node("Identity", [solo_out], ["y"])],
                             solo_inits, "x", n, "y", n_out, kind)
        out_names = (names + [f"missing_{names[j]}" for j in params["indicator_feature_index"]]
                     if kind == "imputer" else names)
        params = {"step": i + 1, "sklearn_step_name": sk_name, "input_columns": names,
                  "output_columns": out_names} | params
        infos.append({"name": kind, "model": solo, "params": params, "n_in": n, "n_out": n_out})
        all_nodes += nodes
        all_inits += inits
        x, n, names = out, n_out, out_names
    combined = _simple_model(all_nodes + [helper.make_node("Identity", [x], ["preprocessed"])],
                             all_inits, INPUT, len(columns), "preprocessed", n, "preprocessor")
    return combined, infos, names


# ---------------------------------------------------------------------------
# estimators: each returns a model with input "x" (float64 or float32)
# ---------------------------------------------------------------------------
def _lightgbm(model, n, classifier=False):
    """LightGBM -> ai.onnx.ml TreeEnsembleRegressor with float64 thresholds and
    leaf values, input float64 (exactly LightGBM's float64 comparisons).

    LightGBM numerical split: NaN goes to the default side if missing_type is
    "NaN"; with missing_type "None" NaN is treated as 0.0; then `x <= threshold`
    goes left.  Output: (n, 1) raw score; classifier: (n, 2) probabilities."""
    dump = model.booster_.dump_model()
    objective = dump.get("objective", "")
    if dump.get("average_output") or dump.get("num_tree_per_iteration", 1) != 1:
        raise NotImplementedError("only single-output gradient boosting is supported")
    if classifier != objective.startswith("binary") or not (
            classifier or objective.startswith(("regression", "huber", "fair", "quantile"))):
        raise NotImplementedError(f"LightGBM objective {objective!r} is not supported")
    A = {k: [] for k in ("nodes_treeids", "nodes_nodeids", "nodes_featureids", "nodes_modes",
                         "nodes_truenodeids", "nodes_falsenodeids", "nodes_missing_value_tracks_true",
                         "target_treeids", "target_nodeids", "target_ids")}
    values, weights = [], []

    def visit(node, tree, counter):
        nid = counter[0]
        counter[0] += 1
        i = len(A["nodes_treeids"])
        A["nodes_treeids"].append(tree)
        A["nodes_nodeids"].append(nid)
        if "split_index" not in node:                                    # leaf
            A["nodes_featureids"].append(0)
            A["nodes_modes"].append("LEAF")
            values.append(0.0)
            A["nodes_truenodeids"].append(0)
            A["nodes_falsenodeids"].append(0)
            A["nodes_missing_value_tracks_true"].append(0)
            A["target_treeids"].append(tree)
            A["target_nodeids"].append(nid)
            A["target_ids"].append(0)
            weights.append(float(node["leaf_value"]))
            return nid
        if node["decision_type"] != "<=" or node["missing_type"] not in ("NaN", "None"):
            raise NotImplementedError(f"LightGBM split {node['decision_type']} / {node['missing_type']}")
        t = float(node["threshold"])
        A["nodes_featureids"].append(int(node["split_feature"]))
        A["nodes_modes"].append("BRANCH_LEQ")
        values.append(t)
        A["nodes_truenodeids"].append(-1)
        A["nodes_falsenodeids"].append(-1)
        A["nodes_missing_value_tracks_true"].append(
            int(node["default_left"]) if node["missing_type"] == "NaN" else int(0.0 <= t))
        A["nodes_truenodeids"][i] = visit(node["left_child"], tree, counter)
        A["nodes_falsenodeids"][i] = visit(node["right_child"], tree, counter)
        return nid

    for t, tree in enumerate(dump["tree_info"]):
        visit(tree["tree_structure"], t, [0])
    trees = helper.make_node(
        "TreeEnsembleRegressor", ["x"], ["score"], domain="ai.onnx.ml", n_targets=1,
        aggregate_function="SUM", post_transform="NONE",
        nodes_values_as_tensor=_tensor("", values), target_weights_as_tensor=_tensor("", weights), **A)
    nodes, inits, out = [trees], [], "score"
    if classifier:
        sig = re.search(r"sigmoid:(\S+)", objective)
        k = float(sig.group(1)) if sig else 1.0
        nodes += [helper.make_node("Mul", ["score", "k"], ["z"]),
                  helper.make_node("Sigmoid", ["z"], ["p1"]),
                  helper.make_node("Sub", ["one", "p1"], ["p0"]),
                  helper.make_node("Concat", ["p0", "p1"], ["probabilities"], axis=1)]
        inits += [_tensor("k", k, np.float32), _tensor("one", 1.0, np.float32)]
        out = "probabilities"
    return _finish(nodes, "lightgbm", [_io("x", [None, n], DOUBLE)],
                   [_io(out, [None, 2 if classifier else 1])], inits,
                   {"": OPSET, "ai.onnx.ml": ML_OPSET})


def _catboost(est, n):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "catboost.onnx"
        est.save_model(str(path), format="onnx",
                       export_parameters={"onnx_domain": "ai.catboost", "onnx_model_version": 1})
        m = onnx.load(str(path))
    old = m.graph.input[0].name                         # CatBoost names its input "features"
    for node in m.graph.node:
        node.input[:] = ["x" if i == old else i for i in node.input]
    m.graph.input[0].name = "x"
    return m


def _sklearn(est, n):
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    return convert_sklearn(est, initial_types=[("x", FloatTensorType([None, n]))],
                           target_opset={"": OPSET, "ai.onnx.ml": ML_OPSET})


def _torch(net, example):
    import torch
    buf = io.BytesIO()
    torch.onnx.export(net.eval(), (torch.from_numpy(example),), buf, input_names=["x"],
                      output_names=["y"], opset_version=OPSET, dynamo=False,
                      dynamic_axes={"x": {0: "n"}, "y": {0: "n"}})
    return onnx.load_from_string(buf.getvalue())


# ---------------------------------------------------------------------------
# graph assembly
# ---------------------------------------------------------------------------
def _elem(model, name):
    for v in list(model.graph.input) + list(model.graph.output):
        if v.name == name:
            return v.type.tensor_type.elem_type
    raise KeyError(name)


def _assemble(parts, links, inputs, outputs, extra_nodes=(), extra_inits=()):
    """Splice several ONNX models into one graph.

    parts : {prefix: model}; every name inside a part gets the prefix
    links : [(source tensor, prefixed part input, ONNX type of that input)] -
            an Identity edge, or a Cast where the types differ
    """
    types = {i.name: i.type.tensor_type.elem_type for i in inputs}
    nodes, inits, opsets = list(extra_nodes), list(extra_inits), {"": OPSET}
    for prefix, m in parts.items():
        m = compose.add_prefix(m, prefix)
        nodes += list(m.graph.node)
        inits += list(m.graph.initializer)
        for o in m.graph.output:
            types[o.name] = o.type.tensor_type.elem_type
        for o in m.opset_import:
            opsets[o.domain] = max(opsets.get(o.domain, 0), o.version)
    for src, dst, elem in links:
        nodes.append(helper.make_node("Identity", [src], [dst]) if types.get(src, elem) == elem
                     else helper.make_node("Cast", [src], [dst], to=elem))
    return _finish(nodes, "nee_model", inputs, outputs, inits, opsets)


def _flatten(src, dst, p):
    """Reshape a (n,) / (n, 1) output to (n,) float32."""
    return ([helper.make_node("Reshape", [src, p + "shape"], [p + "flat"]),
             helper.make_node("Cast", [p + "flat"], [dst], to=FLOAT)],
            [_tensor(p + "shape", [-1], np.int64)])


def _pipeline_graph(pre_model, est_model, n_in):
    """features (float64) -> [preprocessing] -> estimator -> nee (n,)."""
    est_in = est_model.graph.input[0].name
    parts = {"est/": est_model}
    links = [("pre/preprocessed" if pre_model else INPUT, "est/" + est_in, _elem(est_model, est_in))]
    if pre_model is not None:
        parts = {"pre/": pre_model} | parts
        links.append((INPUT, "pre/" + INPUT, DOUBLE))
    nodes, inits = _flatten("est/" + est_model.graph.output[0].name, OUTPUT, "post/")
    return _assemble(parts, links, [_io(INPUT, [None, n_in], DOUBLE)], [_io(OUTPUT, [None])],
                     nodes, inits)


def _mlp_branch(mlp, columns):
    """TorchMLPRegressor -> (graph: features -> preprocessing -> float32 -> network, step infos)."""
    pre, infos, names = preprocessing_models(mlp.pre_, columns)
    net = _torch(mlp.net_, np.zeros((2, len(names)), np.float32))
    return _pipeline_graph(pre, net, len(columns)), infos


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def _unwrap(final):
    """SelectedModel -> (estimator, selected feature list); plain estimator -> (est, None)."""
    if hasattr(final, "selector_"):
        return final.estimator_, list(final.selected_)
    return final, None


def build_onnx(final, columns: list[str]):
    """Return (model.onnx proto, preprocessing infos, description dict) for a fitted model."""
    from sklearn.pipeline import Pipeline
    from .dl import SequenceRegressor, TorchMLPRegressor
    from .two_stage import SOURCE_MIN, TwoStageNEE
    est, _ = _unwrap(final)
    n = len(columns)
    desc = {"input": {"name": INPUT, "dtype": "float64", "shape": ["n_rows", n],
                      "missing_values": "NaN", "columns": "feature_columns, in this order"},
            "output": {"name": OUTPUT, "dtype": "float32", "shape": ["n_rows"], "unit": "g C m-2 d-1"}}

    if isinstance(est, Pipeline):
        reg, pre_pipe = est.named_steps["model"], est.named_steps["pre"]
        pre, infos, names = preprocessing_models(pre_pipe, columns)
        kind = type(reg).__name__
        m = (_lightgbm(reg, len(names)) if kind == "LGBMRegressor" else
             _catboost(reg, len(names)) if kind == "CatBoostRegressor" else
             _sklearn(reg, len(names)))
        desc |= {"estimator": kind,
                 "inference": "features -> model.onnx" + (" (imputer -> trees)" if pre else "") + " -> nee"}
        return _pipeline_graph(pre, m, n), infos, desc

    if isinstance(est, TorchMLPRegressor):
        model, infos = _mlp_branch(est, columns)
        desc |= {"estimator": "TorchMLPRegressor (PyTorch MLP)",
                 "inference": "features -> model.onnx (clipper -> imputer -> scaler -> network) -> nee"}
        return model, infos, desc

    if isinstance(est, SequenceRegressor):
        pre, infos, names = preprocessing_models(est.pre_, columns)
        n_ch = len(names) + 1
        net = _torch(est.net_, np.zeros((2, est.seq_len, n_ch), np.float32))
        nodes, inits = _flatten("est/y", OUTPUT, "post/")
        model = _assemble({"est/": net}, [("windows", "est/x", FLOAT)],
                          [_io("windows", [None, est.seq_len, n_ch])], [_io(OUTPUT, [None])], nodes, inits)
        infos.append({"name": "preprocessor", "model": pre, "params": None, "n_in": n, "n_out": len(names)})
        desc |= {"estimator": f"SequenceRegressor ({est.cell.upper()})",
                 "input": {"name": "windows", "dtype": "float32", "shape": ["n_rows", est.seq_len, n_ch],
                           "content": f"for each day to predict: the preprocessed predictors of the previous "
                                      f"{est.seq_len} calendar days of the same tower (oldest first, the day "
                                      "itself last) + an 'observed' channel"},
                 "inference": "features -> preprocessing/preprocessor.onnx (per day, float64 -> cast to "
                              "float32) -> src.sequences.calendar_sequences + sequence_windows (per tower) -> "
                              "model.onnx -> nee",
                 "sequence": {"seq_len": est.seq_len, "ffill_limit_days": est.ffill_limit, "n_channels": n_ch,
                              "channels": names + ["observed"],
                              "gap_rule": f"missing calendar days are forward-filled for up to {est.ffill_limit} "
                                          f"days, otherwise 0 with observed = 0; each tower starts with "
                                          f"{est.seq_len - 1} zero rows"}}
        return model, infos, desc

    if isinstance(est, TwoStageNEE):
        clf = _lightgbm(est.clf_, n, classifier=True)
        sink, sink_infos = _mlp_branch(est.reg_sink_, columns)
        source, source_infos = _mlp_branch(est.reg_source_, columns)
        P = "route/"
        f_src = P + "src_clip" if est.sign_consistent else "f_source"
        f_snk = P + "sink_clip" if est.sign_consistent else "f_sink"
        nodes = [
            helper.make_node("Gather", ["clf/probabilities", P + "one_i"], ["p_source"], axis=1),
            helper.make_node("Identity", ["sink/" + OUTPUT], ["f_sink"]),
            helper.make_node("Identity", ["source/" + OUTPUT], ["f_source"]),
            helper.make_node("GreaterOrEqual", ["p_source", P + "thr"], [P + "is_source"]),
            helper.make_node("Min", ["f_sink", P + "zero"], [P + "sink_clip"]),
            helper.make_node("Max", ["f_source", P + "src_min"], [P + "src_clip"]),
            helper.make_node("Where", [P + "is_source", f_src, f_snk], ["nee_hard"]),
            helper.make_node("Mul", ["p_source", "f_source"], [P + "a"]),
            helper.make_node("Sub", [P + "one", "p_source"], [P + "q"]),
            helper.make_node("Mul", [P + "q", "f_sink"], [P + "b"]),
            helper.make_node("Add", [P + "a", P + "b"], ["nee_soft"]),
            helper.make_node("Identity", ["nee_hard" if est.mode == "hard" else "nee_soft"], [OUTPUT]),
        ]
        inits = [_tensor(P + "one_i", 1, np.int64), _tensor(P + "thr", est.threshold, np.float32),
                 _tensor(P + "zero", 0.0, np.float32), _tensor(P + "src_min", SOURCE_MIN, np.float32),
                 _tensor(P + "one", 1.0, np.float32)]
        outs = [_io(k, [None]) for k in (OUTPUT, "p_source", "f_sink", "f_source", "nee_hard", "nee_soft")]
        model = _assemble({"clf/": clf, "sink/": sink, "source/": source},
                          [(INPUT, "clf/x", DOUBLE), (INPUT, "sink/" + INPUT, DOUBLE),
                           (INPUT, "source/" + INPUT, DOUBLE)],
                          [_io(INPUT, [None, n], DOUBLE)], outs, nodes, inits)
        infos = ([i | {"name": "sink_" + i["name"]} for i in sink_infos]
                 + [i | {"name": "source_" + i["name"]} for i in source_infos])
        desc |= {"estimator": "TwoStageNEE (LightGBM classifier + sink MLP + source MLP)",
                 "inference": "features -> model.onnx (classifier; each regressor with its own clipper -> "
                              "imputer -> scaler -> network; routing) -> nee",
                 "extra_outputs": {"p_source": "classifier P(NEE > 0)", "f_sink": "sink regressor output",
                                   "f_source": "source regressor output",
                                   "nee_hard": "classifier-routed prediction",
                                   "nee_soft": "p_source * f_source + (1 - p_source) * f_sink"},
                 "routing": {"mode": est.mode, "threshold": est.threshold,
                             "sign_consistent": est.sign_consistent, "source_min": SOURCE_MIN,
                             "rule": "P(source) >= threshold -> max(f_source, source_min) else min(f_sink, 0)"}}
        return model, infos, desc

    raise NotImplementedError(f"no ONNX export for {type(est).__name__}")


def _versions():
    out = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "sklearn", "onnx", "onnxruntime", "skl2onnx", "lightgbm",
                "catboost", "torch"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            pass
    return out


def _jsonable(obj):
    return json.loads(json.dumps(obj, default=str))


def export_model(final, out_dir, *, run_name: str, candidate_features: list[str], temporal: bool,
                 config: dict | None = None, train_df: pd.DataFrame | None = None,
                 loso_summary: str | Path | None = None) -> dict:
    """Write model.onnx, preprocessing/*.onnx|json and metadata.json to `out_dir`.

    final              fitted final model (SelectedModel or estimator)
    candidate_features predictors offered to the feature selection
    temporal           feature set: True = `fe` (with rolling windows), False = `phys`
    config             model configuration (copied into the metadata)
    train_df           training table (row / tower / date counts)
    loso_summary       *_summary.csv of the LOSO run (scores copied into the metadata)
    """
    out_dir = Path(out_dir)
    (out_dir / "preprocessing").mkdir(parents=True, exist_ok=True)
    for old in (out_dir / "preprocessing").glob("*"):        # no stale files from earlier exports
        old.unlink()
    est, selected = _unwrap(final)
    columns = selected or list(candidate_features)
    model, infos, desc = build_onnx(final, columns)
    onnx.save(model, str(out_dir / "model.onnx"))

    steps = []
    for info in infos:
        path = f"preprocessing/{info['name']}.onnx"
        onnx.save(info["model"], str(out_dir / path))
        entry = {"name": info["name"], "onnx_path": path, "n_inputs": info["n_in"], "n_outputs": info["n_out"]}
        if info["params"] is not None:
            jpath = f"preprocessing/{info['name']}.json"
            (out_dir / jpath).write_text(json.dumps(info["params"], indent=2))
            entry |= {"type": info["params"]["type"], "params_path": jpath}
        else:
            entry |= {"type": "clipper -> imputer -> scaler (all steps in one graph)"}
        steps.append(entry)
    sequence = "sequence" in desc
    preprocessing = {
        "embedded_in_model_onnx": bool(steps) and not sequence,
        "steps": steps,
        "note": ("No imputation or scaling: missing values are passed to the trees as NaN, as in training."
                 if not steps else
                 "Fitted on all training towers. Already inside model.onnx - do not apply again; the "
                 "separate files are for inspection and reuse."
                 if not sequence else
                 "Apply preprocessing/preprocessor.onnx to every day before building the windows "
                 "(model.onnx contains the network only)."),
    }

    required = required_raw_columns(temporal, columns)
    meta = {
        "model_name": run_name,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "target_column": TARGET,
        "target_unit": "g C m-2 d-1",
        "sign_convention": "NEE > 0: CO2 source (emission); NEE < 0: CO2 sink (uptake)",
        "feature_columns": columns,
        "n_features": len(columns),
        "onnx_model_path": "model.onnx",
        "paths_relative_to": "the directory containing this metadata file",
        "onnx_opset": {o.domain or "ai.onnx": o.version for o in model.opset_import},
        **desc,
        "preprocessing": preprocessing,
        "raw_input": {
            "required_columns": required,
            "data_sources": data_sources(required),
            "note": "minimum input: the identifiers, the inputs of the selected engineered features "
                    "and the selected raw predictors; other columns are ignored",
            "total_precipitation": PRECIPITATION_DEFINITION,
            "total_precipitation_note": "daily precipitation total (m): sum of the day's ERA5-Land "
                                        "total_precipitation_hourly values",
            "missing_value_code": FLUXNET_MISSING,
            "cleaning": "src.preprocessing.prepare_raw: lower-case column names, date from year/month/day, "
                        f"{FLUXNET_MISSING:g} -> NaN in numeric columns, sort by site_id and date",
        },
        "feature_engineering": {
            "function": "src.feature_engineering.build_features",
            "temporal": temporal,
            "feature_set": "fe" if temporal else "phys",
            "history": ("rolling windows look back up to 90 days per tower (min_periods=1): pass each tower "
                        "with at least 90 earlier days, otherwise its first days use shorter windows"
                        if temporal else "no rolling-window features"),
        },
        "feature_selection": ({"method": final.selector_.method, "k": final.selector_.k,
                               "n_candidates": len(candidate_features),
                               "note": "selected once on all training towers; only feature_columns are used"}
                              if selected else None),
        "inference_entry_point": f"from src.inference import NEEPredictor; "
                                 f"NEEPredictor('models/{run_name}').predict(raw_dataframe)",
        "training": ({"data_file": Path(DATA_PATH).name,
                      "n_rows": int(len(train_df)), "n_towers": int(train_df[SITE_COL].nunique()),
                      "date_min": str(train_df[DATE_COL].min().date()),
                      "date_max": str(train_df[DATE_COL].max().date())} if train_df is not None else None),
        "configuration": _jsonable(config) if config is not None else None,
        "software_versions": _versions(),
    }
    if loso_summary is not None and Path(loso_summary).exists():
        s = pd.read_csv(loso_summary).iloc[0]
        keys = ["rmse", "mae", "r2", "mbe", "r", "balanced_accuracy", "f1_macro", "mcc"]
        meta["loso_validation"] = {
            "description": "Leave-One-Site-Out CV; metrics per validation tower, aggregated across towers",
            "n_towers": int(s["n_sites"]),
            **{f"{k}_{a}": round(float(s[f"{k}_{a}"]), 4) for k in keys for a in ("mean", "std", "median")}}
    (out_dir / METADATA).write_text(json.dumps(meta, indent=2))
    return meta


def verify_export(final, X: pd.DataFrame, train_df: pd.DataFrame, model_dir, raw_df: pd.DataFrame,
                  tolerance: float = TOLERANCE) -> dict:
    """Production check: raw table -> NEEPredictor (cleaning, feature engineering,
    ONNX) vs. the fitted Python model on the training rows.  The result is stored
    in metadata.json (`onnx_parity_check`)."""
    from .inference import NEEPredictor
    ref = pd.DataFrame({SITE_COL: train_df[SITE_COL].to_numpy(), DATE_COL: train_df[DATE_COL].to_numpy(),
                        "python": np.asarray(final.predict(X), float)})
    onx = NEEPredictor(model_dir).predict(raw_df)
    chk = ref.merge(onx, on=[SITE_COL, DATE_COL], how="left", validate="one_to_one")
    diff = (chk["nee_pred"] - chk["python"]).abs()
    res = {"description": "raw CSV -> NEEPredictor (prepare_raw, build_features, ONNX) vs. the fitted "
                          "Python model, all training rows",
           "n_rows": int(len(chk)), "n_missing_predictions": int(chk["nee_pred"].isna().sum()),
           "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
           "p99_abs_diff": float(diff.quantile(0.99)),
           "n_rows_above_tolerance": int((diff > tolerance).sum()), "tolerance": tolerance,
           "sign_agreement": float(np.mean((chk["nee_pred"] > 0) == (chk["python"] > 0)))}
    res["passed"] = res["n_missing_predictions"] == 0 and res["n_rows_above_tolerance"] == 0
    path = Path(model_dir) / METADATA
    meta = json.loads(path.read_text())
    meta["onnx_parity_check"] = res
    path.write_text(json.dumps(meta, indent=2))
    return res
