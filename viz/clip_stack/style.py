"""Channel names, colour limits and colour ramps shared by the static and interactive figures."""

# (group title, what it is, channels, ramp, low, high, tick labels)
GROUPS = [
    ("Concentration", [("c", "")], "diverging", 0.9955, 1.0045, ("0.9955", "1", "1.0045")),
    ("Velocity", [("v", "x"), ("v", "y")], "diverging", -3.6, 3.6, ("−3.6", "0", "3.6")),
    ("Orientation tensor, diagonal", [("D", "xx"), ("D", "yy")], "sequential", 0.0, 1.0, ("0", "0.5", "1")),
    ("Orientation tensor, off-diagonal", [("D", "xy"), ("D", "yx")], "diverging", -0.5, 0.5, ("−0.5", "0", "0.5")),
    ("Strain-rate tensor", [("E", "xx"), ("E", "xy"), ("E", "yx"), ("E", "yy")], "diverging", -1.6, 1.6, ("−1.6", "0", "1.6")),
]
# Stack order is the loader's channel order.
CHANNELS = [("c", ""), ("v", "x"), ("v", "y"), ("D", "xx"), ("D", "xy"), ("D", "yx"), ("D", "yy"),
            ("E", "xx"), ("E", "xy"), ("E", "yx"), ("E", "yy")]
BLOCKS = [("Concentration", [0]), ("Velocity", [1, 2]), ("Orientation tensor", [3, 4, 5, 6]),
          ("Strain-rate tensor", [7, 8, 9, 10])]

RAMPS = {
    "diverging": ["#0e3d7e", "#1b64be", "#519ced", "#b6d5f8", "#efefef", "#fbc9c5", "#f0706d", "#c22f33", "#7c1318"],
    "sequential": ["#eef5fe", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0a2c5c"],
}


def scale(channel):
    """Return (group index, ramp name, low, high) for a channel index."""
    for index, (_, members, ramp, low, high, _) in enumerate(GROUPS):
        if CHANNELS[channel] in members:
            return index, ramp, low, high
    raise KeyError(channel)
