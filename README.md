# installation
requires python version >= 3.12

### linux

```
python -m venv .venv
source .venv/bin/activate
pip install .
lava-lamp
```

### windows
for the windows os simply:

1. replace your windows OS with linux
2. see the linux instructions

# future work
this is a first pass just to get the look/feel where I wanted it.
the algorithm is very much so not exactly optimal, using spatial hashing or similar should allow this to get from O(n**2) to O(n).
additionally it would be interesting to have some kind of runtime config screen that lets you took parameters while it is executing

# demo
![Demo](assets/lamp.gif)
