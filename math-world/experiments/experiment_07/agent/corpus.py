# other questions, written by hand in the style of school maths (not copied from any test set); numbers are random
import random
TM=["What is {a} + {b}?","What is {a} - {b}?","What is -{a} + {b}?","What is -{a} - {b}?","What is {d} + {e}?","What is {d} - {e}?","{a} + {b}","{a} - {b}","{a}+{b}","{d}+{e}","-{a}+{b}","-{a} - {b}",
"What is {a} times {b}?","What is {a}*{b}?","{a}*{b}","{d}*{b}","-{a}*{d}","Multiply {a} and {d}.","Product of {a} and -{b}.","Divide {a} by {b}.","What is {a} divided by {b}?","Calculate {a} divided by -{b}.",
"Solve {p}*x + {a} = {b} for x.","Solve -{p}*x - {a} = -{b}*x + {c} for x.","Solve {p}*x - {a} = 0, {p}*x + {r}*y - {b} = 0 for x.","Let x**2 - {p}*x + {r} = 0. What is x?","Factor x**2 + {a}*x + {b}.","Factor -{p}*x**2 - {a}*x.",
"What is the derivative of {p}*x**2 - {a}*x + {b} wrt x?","Find the second derivative of -{p}*y**3 + {a}*y**2 - {b}*y.","Expand (x - {p})*(x + {r}).","Expand (-{p}*x + {a})*(x - {r}).","Collect the terms in {a}*x - {b}*x + {c}.","Collect the terms in -{p} + {a}*y - {b} - {c}*y.",
"Let f(x) = {p}*x - {a}. What is f({r})?","Let g(h) = h**2 + {p}*h - {a}. Determine g(-{r}).","Let f(x) = -x + {p}. Let g(x) = {r}*x - {a}. Determine f(g(x)).","What is the next term in {a}, {b}, {c}?","What is the next term in -{a}, -{b}, -{c}?","What is the u'th term of {p}, {a}, {b}, {c}?",
"Is {a} a prime number?","Is {b} a multiple of {p}?","Is {a} a composite number?","List the prime factors of {a}.","What is the greatest common divisor of {a} and {b}?","Calculate the least common multiple of {a} and {b}.","What is the remainder when {a} is divided by {p}?",
"Round {d} to one decimal place.","Round -{d} to the nearest integer.","What is the hundreds digit of {c}?","What is {p}/{a} of {b}?","How many grams are there in {d} kilograms?","Convert {a} minutes to hours.","What is {p} minutes after 4:15 PM?","How many minutes are there between 1:20 AM and 3:45 AM?",
"Sort {a}, -{b}, {p}, {c}.","Sort {a}, {d}, -{p} in descending order.","What is the biggest value in {d}, -{a}, {p}/{r}?","Which is bigger: {d} or {a}?","Is {a} < {b}?","Are {a} and {b} equal?","What is the closest to -{p} in {d}, {a}, -{r}?","What is the second smallest value in {a}, -{b}, {d}?",
"({a} - {b}) + {p}","{a} - ({b} + -{p})","Evaluate {a} + -{b} + {p} - -{r}.","What is the value of ({a} - {b}) + ({p} - {r})?","What is {a} + (-{b} - {p})?","Evaluate ({p}/{r})/({a}/{b}).","{a}/{b}*{p}/{r}","Calculate -{p}*({a}/{b}).",
"Simplify x**{p}*x**{r} assuming x is positive.","Simplify (sqrt({a}) + {p})*-{r}.","Simplify z/z**(-{p}) assuming z is positive.","What is the square root of {c} to the nearest integer?","In base {p}, what is {r} - -{b}?","What is {a} (base 10) in base 7?","In base 9, what is {p} + {r}?",
"Two letters picked without replacement from aabbbc. What is prob of picking 1 a and 1 b?","Calculate prob of picking 2 m when two letters picked without replacement from mmmkk.","Let h = {a} - {b}. What is h?","Let x = {a} - {b}. Suppose {p}*y = x. Is y a multiple of {r}?","Suppose {p}*k + {a} = {b}. Let j = k - -{r}. Calculate j.","Let q = -{a} + {b}. Round q to the nearest ten.",
"What is {a} +{b}?","What is {a}+ {b}?","What is {a} -{b}?","What is -{a}?","What is +{p}?","What is {a}?","What is {p}*-{a}?","Put {a}, -{b}, {c} in increasing order.","What is {a} less than {b}?","What is the difference between {a} and {b}?","Add {a} and {d}.","Subtract {a} from {b}.","Total of {d} and -{a}."]
def corpus(n,seed):
    r=random.Random(seed); out=[]
    def num(): return r.randrange(1,10) if r.random()<.35 else r.randrange(10,100) if r.random()<.6 else r.randrange(100,10**r.choice([3,4,5]))
    for i in range(n):
        out.append(TM[i%len(TM)].format(a=num(),b=num(),c=num(),p=r.randrange(2,10),r=r.randrange(2,10),d=f"{num()}.{r.randrange(1,99)}",e=f"0.{r.randrange(1,999)}"))
    return out
