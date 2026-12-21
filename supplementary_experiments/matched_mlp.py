"""Match trainable parameters, never choose a width by test or validation score."""
def params(d, c, a=64, b=32):
    return (d+1)*a + (a+1)*b + (b+1)*c


def match(d, c, target):
    candidates = ((a, b) for a in range(64,340) for b in range(32,180)
                  if 18*b <= 10*a <= 22*b)
    def rank(pair):
        a,b = pair
        return (abs(params(d,c,a,b)-target), abs(a/b-2), a)
    widths = min(candidates, key=rank)
    if abs(params(d,c,*widths)-target)/target > .01:
        raise ValueError("No width within 1 percent")
    return widths
