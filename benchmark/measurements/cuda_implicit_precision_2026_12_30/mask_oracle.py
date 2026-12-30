import random
def sums(digits, first=0):
    return tuple(sum(word << (24*(j+first)) for j,word in enumerate(digits[k::5])) for k in range(5))
def validate(digits,count):
    mask=0
    for i in range(min(count,len(digits))):
        for j in range(i,len(digits),count):
            if digits[j]: mask|=1<<(j//10)
    if mask==0:
        assert sums(digits)==(0,)*5
        return
    upper = 2*mask.bit_length()
    lower = 2*((mask & -mask).bit_length()-1)
    assert 0<=lower<upper<=90
    assert sums(digits)==sums(digits[5*lower:5*upper],lower)
rng=random.Random(298)
tested=0
for count in (3,5,21,75,495,729,4913):
    digits=[0]*450
    validate(digits,count)
    for j in range(450):
        digits[j]=(-1)**j
        validate(digits,count)
        digits[j]=0
        tested+=1
    for _ in range(300):
        a,b=sorted((rng.randrange(450),rng.randrange(450)))
        digits=[0]*450
        for j in range(a,b+1):
            if rng.random()<0.2: digits[j]=rng.randrange(-2**62,2**62)
        validate(digits,count)
        tested+=1
print("Validated masks and all five exact sums on",tested,"sparse arrays plus seven empty arrays")
