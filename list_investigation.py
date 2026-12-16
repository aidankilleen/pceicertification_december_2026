numbers = [1, 4, 3, 2, 7, 6, 5, 8, 10, 5]


print (numbers)
print (numbers[0])
print (numbers[-1])
print (len(numbers))

# print (numbers[len(numbers)])

print (numbers[3:8:2])  # [start:stop:step]

numbers = [0, 1, 2, 3, 4, 5, 6, 7, 8]
print (numbers)

# slicing - [::] 
print (numbers[3:8])  # [start:stop:step] start is inclusive, stop is exclusive

# in python things tend to be logically consistent
# watch out for start:stop:step - they will usually behave the same as here


print (numbers[:5]) # leave out start - assumes 0
print (numbers[5:]) # leave out stop - assumes the end

print (numbers[:])  # this creates a copy of the list

print (numbers[::-1]) # step of -1 reverses the list

# this does not create a copy
# it is just two variables that are referring to  the same list
numbers_copy = numbers

# if you want to copy use this instead
numbers_copy = numbers[:]
numbers_copy[0] = 9999

print (numbers)
print (numbers_copy)









