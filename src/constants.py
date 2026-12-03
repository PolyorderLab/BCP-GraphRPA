"""Define block-count topology indices and plotting color mappings."""

TOPO_MAP = {
    "Random_2blocks": 0,
    "Random_3blocks": 1,
    "Random_4blocks": 2,
    "Random_5blocks": 3,
    "Random_6blocks": 4,
}

TOPO_MAP_REV = {v: k for k, v in TOPO_MAP.items()}

COLOR_MAP_TOPO = {
    0: 'green',
    1: 'royalblue',
    2: 'magenta',
    3: 'orange',
    4: 'purple',
}
