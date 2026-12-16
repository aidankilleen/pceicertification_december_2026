# functions_investigation.py


print ("Welcome Aidan")
print ("Welcome Mary")
print ("Welcome Alice")


# Prime Directive
# D.R.Y.
# Don't Repeat Yourself


def start_process():
    # TBD finish this off
    pass    # a valid line of code that does nothing
            # useful when creating a stub for a function

def stop_process():
    # TBE
    pass







# functions are a great way to avoid repetition
def greet(name, greeting="Welcome", count=1):
    for i in range(count):
        print (f"{greeting} {name}")

names = ["Aidan", "Mary", "Alice"]

for name in names:
    greet(name)

greet ("Seamus", "Failte",  3)
greet (count=5, greeting="Wilkommen", name="Hans")
greet(name="Fred")











