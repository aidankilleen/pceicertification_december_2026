# lambda_investigation.py

#l = [1, 2, 3, 4, 5]

def process(a, b, operation):
    return operation(a, b)

def add(a, b):
    return a + b

def multiply(a, b):
    return a * b

answer = process (10, 20, add)
print (f"The answer is {answer}")

answer = process (10, 20, multiply)
print (f"The answer is {answer}")

answer = process (10, 20, lambda a,b: a-b)
print (f"The answer is {answer}")


