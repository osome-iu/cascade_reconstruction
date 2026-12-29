# `follower_only/`

Code for the Bluesky follower-only analyses (Supplementary Information) should be saved here.

### Contents
- `run_follower_only_pipeline.sh`: runs every script below in order.
- `001_reconstruct_cascades_tid.py`: reconstructs all cascades with TID, using the follower network.
- `002_generate_tid_network.py`: builds the TID reshare network.
- `003_reconstruct_cascades_pdi_follower_only.py`: reconstructs all cascades with PDI, restricting potential parents to followed accounts.
- `004_generate_pdi_follower_only_networks.py`: builds the PDI-follower-only reshare networks.
- `005_calculate_node_centralities.py`: node centralities for the TID and PDI-follower-only networks.
- `006_calculate_centrality_jaccard.py`: top-k overlap with the naive network.
- `007_calculate_strength_change.py`: change in node strength relative to the naive network.
- `008_calculate_strength_correlations.py`: node strength correlations with the naive network.
- `009_detect_communities.py`: community detection and comparison with the naive network's partition.
