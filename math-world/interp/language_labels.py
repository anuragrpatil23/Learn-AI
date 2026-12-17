"""Labels written by Claude after reading the top examples of 30 neurons (learn-ai experiment 5).
24 are from a random sample; 6 were picked because they stand out on sums (marked picked). Adds "note" to out/map/neurons.json."""
import json
from hooks import ROOT
OUT = ROOT / "interp/out/map"
NOTES = {
 (0, 1940): "the minus sign of a negative number added on, as in '24 + -74'",
 (0, 1108): "the comma between the numbers of a sequence, after a long number",
 (0, 2029): "the second digit of a number that starts with 9",
 (1, 1976): "'Let' at the start of a new sentence",
 (1, 1140): "a decimal point after a one-digit number, mostly in multiplication",
 (1, 60): "the full stop or question mark that ends a common-denominator question",
 (1, 1805): "what follows a lone letter when it is divided, as in 'x/(-143)'",
 (2, 956): "the bracket closing a small negative number, as in '(-6)'",
 (2, 1938): "the end of a term with a power, as in '391*t**2', just before the next sign",
 (3, 1332): "a one-digit number that opens a bracket or a count, as in '((5 + '",
 (3, 106): "the space after a sentence that ended in a long number",
 (3, 322): "the '*' after a leading 2 or -2 in a definition, as in 'b(i) = 2*i'",
 (4, 1921): "the space before '=' when the left side has just ended in a number",
 (4, 1009): "a letter used as a power, as in 'a**b'",
 (5, 1021): "a digit inside a square root or an early number of a sequence",
 (6, 887): "just after a term that is zero, as in '+ 0 - '",
 (6, 745): "the power that follows a letter with a coefficient, as in '3*y**5'",
 (7, 568): "the power of the first term while writing a sequence's formula, and some answer digits",
 (8, 1822): "a 2 opening the first number after 'What is'",
 (8, 541): "in an answer, the place where the next piece is a 1",
 (8, 7): "inside an answer, mostly in lists of prime factors",
 (9, 857): "the place just before a minus sign; it waits for '-'",
 (9, 882): "the second '*' of a power, where the power's digit comes next; it raises 2 and 3",
 (9, 679): "the space after a sentence when a sorting question comes next; it raises 'Put' and 'Sort'",
 (3, 623): "picked: the decimal point after one leading digit, as in '0.7'; also fires a little on the '+' in '4+3'",
 (8, 1640): "picked: the second digit of the first number after 'What is'; also fires on the 3 in '4+3'",
 (9, 1294): "picked: digits inside the first number after 'What is'",
 (9, 1103): "picked: places where a space comes next",
 (6, 753): "picked: the space between a sign and a long number, as in '+ 6105'",
 (0, 1649): "picked: the space before a sign that follows a lone letter, as in 'q - 11'",
}
N = json.loads((OUT / "neurons.json").read_text())
by = {(n["layer"], n["index"]): n for n in N}
for k, v in NOTES.items():
    by[k]["note"] = v
tmp = OUT / "neurons.tmp"; tmp.write_text(json.dumps(N)); tmp.replace(OUT / "neurons.json")
(OUT / "language_labels.json").write_text(json.dumps([dict(layer=l, index=i, rule_label=by[l, i]["label"], note=v) for (l, i), v in NOTES.items()], indent=1))
print(len(NOTES), "notes written")
