# string_investigation.py


s = "this is a string"
s = 'this is also a string'


s = """
this is a multiline string
it has more than one line
"""

"""
this is a multiline comment


"""
s = "abcdefghijklmnopqrstuvwxyz"
print (s)

# python is logically consistent
print (len(s))
print (s[0])
print (s[-1])

# print (s[26])


print (s[6:15])
print (s[:15])
print (s[15:])

print (s[::2])

# step of -1 reverses
print (s[::-1])


# strings are immutable
#s[0] = "A"

# can't I do this isn't this mutability
# new string objects are created for any changes to a string variable
# you can see this with the id() function
name = "Aidan"
print (name)
print (id(name))
name = "Aidan Killeen"
print (name)
print (id(name))

n = 10
print (id(n))


first_name = "Aidan"
last_name = "Killeen"

title = "Technical Trainer"

# logical consistency - it makes sense to add two string
message = first_name + " " + last_name + " Job:" + title

print (message)

message = f"{first_name} {last_name} Job:{title}"

print (message)

print ("aidan\nkilleen")

# \t - tab \" - puts in a quote \' puts in a single quote \\ - backslash

a = 10
b = 20
message = f"""
\t{a}
+\t{b}
==========
\t{a + b}

"""
print (message)










































