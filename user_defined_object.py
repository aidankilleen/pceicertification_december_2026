# user_defined_object.py


class User():

    def __init__(self, name, email):         # like the constructor in c++ etc
        self.name = name         # self refers to this object
        self.email = email

    def __str__(self):
        return f"User: {self.name} {self.email}"
    
    def display(self):
        print (f"User: {self.name} {self.email}")


u = User("Alice", "alice@gmail.com")
u.display()

print (u)
print (u.name)
print (u.email)

u = User("Bob", "bob@gmail.com")

print (u)
print (u.name)
print (u.email)