"""Top-two separation relative to the combined winning and runner-up mass."""
from fractions import Fraction

def normalized(vectors,w):
    q=[sum(x*y for x,y in zip(w,col)) for col in zip(*vectors)]
    if len(q)<2:raise ValueError('two aligned classes required')
    order=sorted(range(len(q)),key=lambda i:(-q[i],i))
    first,second=(q[k] for k in order[:2])
    return order[0],Fraction(first-second,first+second) if first+second else Fraction(0)
