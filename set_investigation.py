# set_investigation.py


s = {1, 2, 3, 2, 1, 2, 3}

print (s)

s = {"red", "green", "red", "green", "blue"}

print (s)

# sets are mutable!!!

s.add("yellow")
s.add("green")
s.add("purple")


print (s)


s1 = {1, 2, 3, 4, 5}

s2 = {2, 4, 6, 8}
print (s1)
print (s2)
print (s1.union(s2))
print (s1.intersection(s2))
print (s1.difference(s2))
print (s2.difference(s1))

print ("=" * 50)
print (s1 | s2)
print (s1 & s2) 
print (s1 - s2)
print (s2 - s1)

# c++ had operator overloading
# java - James Gosling
# no operator overloads in Java 
# C# has no operator overloads

# python absolutely loves the idea of operator overloading and you'll find it 
# in many places

l1 = [1, 2, 3]
l2 = [4, 3, 2]

print (l1 + l2) # + operator for lists

print (l1 * 3) # * operator for lists


# does it make sense that I can add or do another operation on my python object
# if the answer is "yes" then you probably can

# the numpy library has a lot of operators for matrix operations





















