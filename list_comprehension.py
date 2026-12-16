# list_comprehension.py
from random import shuffle


numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

even_numbers = []

for number in numbers:
    if number % 2 == 0:
        even_numbers.append(number)

print (numbers)        
print (even_numbers)

# List Comprehension
# pythonic way to do this:
odd_numbers = [number for number in numbers if number % 2 == 1]
print (odd_numbers)

# map the list
names = ["alice", "bob", "carol", "dan"]
capitalised_names = [name.capitalize() for name in names]

print (names)
print (capitalised_names)

# combine 2 lists
colours = ["red", "green", "blue"]
products = ["pen", "pencil", "crayon"]

product_list = [f"{colour} {product}"  for colour in colours for product in products]


values = ["A", 2, 3, 4, 5, 6, 7, 8, 9, 10, "J", "Q", "K"]
suits = ["H", "S", "D", "C"]

cards = [f"{value}{suit}" for suit in suits for value in values]

shuffle(cards)

print (cards)

h1 = cards[::4]
h2 = cards[1::4]
h3 = cards[2::4]
h4 = cards[3::4]

print (h1)
print (h2)
print (h3)
print (h4)



