from common.settings import get_config
from model.architectures.registry import ARCHITECTURE_REGISTRY


def build_model(config):
    m = config.model.model     
    a = config.model.attention
    l = config.model.mlp
    n = config.model.normalization

    arch_name = m.architecture
    arch_cls = ARCHITECTURE_REGISTRY[arch_name]

    return arch_cls(
        vocab_size=m.vocab_size,
        num_layers=m.num_layers,
        hidden_size=m.hidden_size,
        head_dim=a.head_dim,
        num_heads=a.num_heads,
        num_kv_heads=a.num_kv_heads,
        use_qk_norm=a.use_qk_norm,
        qk_norm_eps=a.qk_norm_eps,
        rope_theta=a.rope_theta,
        max_position_embeddings=m.max_position_embeddings,
        intermediate_size=l.intermediate_size,
        norm_eps=n.eps,
        tie_word_embeddings=m.tie_word_embeddings,
        attention_type=a.type,
        mlp_type=l.type,
        norm_type=n.type,
    )