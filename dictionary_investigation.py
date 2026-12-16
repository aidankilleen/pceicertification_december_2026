# dictionary_investigation.py


d = {
    "name": "Aidan",
    "title": "Trainer", 
    "address": "Cork Airport Busines Parkm", 
    "email": "apk@gmail.com"
}

print (d)
print (d["name"])
print (d["email"])

#print (d["doesntexist"])

print (len(d))

for key in d:
    print (f"{key}:{d[key]}")

# dictionaries are mutable!
d["phone"] = "(021)4532121"
print (d)

print (d.keys())
print (d.values())
print (d.items())




l = [1,2,3]
print(l)
print(id(l))

l = [3,2,1]
print(l)
print(id(l))

l[0] = 4
print(l)
print(id(l))


