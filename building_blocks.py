# building_blocks.py
# 
# from random import randint



from random import randint, shuffle


print ("building blocks")   # you can put comments at the end of a line

# Pythonic - these are features in python that are unique to python
# firstName = "Aidan"

# variables
# no need to declare variables
first_name = "Aidan"
n = 12345
b = True
f = 1.23456

# python you can change the type of a variable after it has been created
f = "one point two"


n = 12.34

a = 10
b = 20

# PEMDAS
# Parenthesis (brackets)
# exponents
# multiplication and division
# addition and subtraction
answer = ((a * b) / 2) + ((7 ** 2) - 12)

# pythonic
# you can multiply a string
print ("*" * 50)

# lists
numbers = [1, 3, 5, 4, 2, 9]    # array 
print (numbers)

print (numbers[0]) # indexes start at 0

# pythonic - negative index
print (numbers[-1]) # negative index goes from the end of the list
#print (numbers[6])

n = 2837462983746123849173028947109823410893471082730137404
n2 = 223908472389472098340298370982374028347280934709823


print (n * n2)

# to use a function from the standard library we need to import it in our code
# we normally put the imports at the top of the
r = randint(1, 10)

print (r)

# if statment
# pythonic things - expression has to evaluate to a boolean (java)
# : introduces a block
# indentation is not optional 
if r < 5:
    print ("r is small")
else:
    print ("r is large")


numbers = [1, 3, 2, 4, 5, 7, 6, 10, 8]

for n in numbers:
    print (n)

print ("*" * 50)
for n in range(5):
    print (n)

print ("*" * 50)

n = 0
while n < len(numbers):

    print (numbers[n])
    n = n + 1


values = [5, 4, 2, 8, 16, 9]

for v in values:
    print ("*" * v)

print (values)

shuffle(values)    

print (values)

shuffle(values)    
print (values)







































