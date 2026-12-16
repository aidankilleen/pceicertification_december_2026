# dictionary_investigation.py


d = {
    "name": "Aidan",
    "title": "Trainer", 
    "address": "Cork Airport Busines Parkm", 
    "email": "aidan.killeen@gmail.com"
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







