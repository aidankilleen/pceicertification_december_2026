# tuple_investigation.py

# tuple is an immutable list
# 
numbers = (0, 1, 2, 3, 4, 5, 6, 7, 8)

print (numbers)

print (numbers[0])
print (numbers[-1])

print (len(numbers))

#print (numbers[9])

print (numbers[3:6])
print (numbers[:5])
print (numbers[5:])

# immutablity - python is obsessed with immutability

# you can't change a value in a tuple
# numbers[0] = 9999

# immutability can give rise to certain optimisations in the interpreter 
# because they can just put things in memory without needing to think about what happens
# if they grow or shrink

# sw engineering point of view there are a whole classification of bugs caused by 
# people changing things that they shouldn't have changed

# lists are mutable
# tuples are not

# list is a function to convert things into a list
lst = list(numbers)
print (lst)

# no protection of keywords or builtin function names
list = [1, 2, 3]

print (list)

#lst = list(numbers)
#print (lst)


# use a tuple to  "destructure" values into variables
l = (1, 2, 3)

(a, b, c) = l

print (a, b, c)

# use a tuple to swap two variables without needing a temporary 

a = 10
b = 20

print (a, b)

t = a
a = b
b = t

print (a, b)

(a, b) = (b, a)

print (a, b)

# the round brackets in a tuple are often optional

a, b = b, a

print (a, b)

a, b, c, d = 1, 2, 3, 4


names = ["Alice", "Bob", "Carol", "Dan"]


i = 0
for name in names:

    print (i, name)
    i = i + 1       # there is no i++

#pythonic way of doing this:

# enumerate returns a list of tuples (index, item)
for (i,name) in enumerate(names):

    print (i, name)

# the round brackets are often left out    
for i,name in enumerate(names):
    print (i, name)


# a tuple with a single item in it
t = (1)  
print (t)

t = (1,)
print (t)




    








































