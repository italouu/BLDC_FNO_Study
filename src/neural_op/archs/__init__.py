from dataclasses import dataclass, asdict
from functools import partial

from src.neural_op.archs.fno            import FNO2d,          fno_step_fn, fno_metric_fn
from src.neural_op.archs.fno_gnn        import FNO_GNN,        fno_gnn_step, fno_gnn_metric_fn
from src.neural_op.archs.fno_bipartite_gnn import (FNO_BipartiteGNN,
                                                  fno_bipartite_gnn_step,
                                                  fno_bipartite_gnn_metric_fn)
from src.neural_op.archs.fno_split_gnn  import (FNO_SplitGNN,
                                                fno_split_gnn_step,
                                                fno_split_gnn_metric_fn)
from src.configs.training               import (FNOConfig, FNO_GNNConfig, FNO_BipartiteGNNConfig,
                                                FNO_SplitGNNConfig)


@dataclass
class ArchEntry:
    cls         : type      # classe do modelo
    cfg_cls     : type      # dataclass de config correspondente
    loader_mode : str       # 'grid', 'vertex' ou 'bipartite' (dataloaders/loaders.build_loaders)
    model_kwargs: callable  # (arch_cfg) -> dict com kwargs do construtor do modelo
    make_step_fn: callable  # (arch_cfg, loss_cfg) -> step_fn(batch, model, loss_fn, device)
    metric_fn   : callable  # (arch_cfg) -> metric_fn(batch, model, device) -> (mae_hw, mae_graph|None)
                            # MAE bruto (sem máscara) para monitoramento em metrics.jsonl,
                            # em T, só sobre a saída final: FNO2d -> mae_hw (grade H×W),
                            # mae_graph=None; demais -> mae_hw=None (grade intermediária
                            # não supervisionada), mae_graph no grafo principal
                            # (nós; elementos na FNO_BipartiteGNN)

    def make_model(self, arch_cfg):
        return self.cls(**self.model_kwargs(arch_cfg))


def _fno_kwargs(cfg):
    return asdict(cfg)


ARCH_REGISTRY: dict = {
    'FNO2d': ArchEntry(
        cls=FNO2d,
        cfg_cls=FNOConfig,
        loader_mode='grid',
        model_kwargs=_fno_kwargs,
        make_step_fn=lambda cfg, lcfg: fno_step_fn,
        metric_fn=lambda cfg: fno_metric_fn,
    ),
    'FNO_GNN': ArchEntry(
        cls=FNO_GNN,
        cfg_cls=FNO_GNNConfig,
        loader_mode='vertex',
        model_kwargs=_fno_kwargs,
        make_step_fn=lambda cfg, lcfg: fno_gnn_step,
        metric_fn=lambda cfg: fno_gnn_metric_fn,
    ),
    # FNO_BipartiteGNN: grafo duplo, elementos = grafo principal (saída (Br, Bθ) por
    # elemento), vértices = auxiliar estático; mode='bipartite' (contrato do layout:
    # src/data_gen/parsers/elem_structure.py; rede: src/neural_op/archs/fno_bipartite_gnn.py).
    'FNO_BipartiteGNN': ArchEntry(
        cls=FNO_BipartiteGNN,
        cfg_cls=FNO_BipartiteGNNConfig,
        loader_mode='bipartite',
        model_kwargs=_fno_kwargs,
        make_step_fn=lambda cfg, lcfg: fno_bipartite_gnn_step,
        metric_fn=lambda cfg: fno_bipartite_gnn_metric_fn,
    ),
    # FNO_SplitGNN: grafo dual de elementos (N_aux) + vértices divididos por material
    # (N_base), os dois com estado e saída. Chunk com as chaves do bipartite + elem_y
    # (src/data_gen/parsers/split_layout.py); loader 'bipartite' repassa elem_y.
    # loss_lambda é da loss, não do construtor: fora do model_kwargs, entra no step_fn.
    'FNO_SplitGNN': ArchEntry(
        cls=FNO_SplitGNN,
        cfg_cls=FNO_SplitGNNConfig,
        loader_mode='bipartite',
        model_kwargs=lambda cfg: {k: v for k, v in asdict(cfg).items() if k != 'loss_lambda'},
        make_step_fn=lambda cfg, lcfg: partial(fno_split_gnn_step, loss_lambda=cfg.loss_lambda),
        metric_fn=lambda cfg: fno_split_gnn_metric_fn,
    ),
}
