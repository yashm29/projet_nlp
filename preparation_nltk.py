import nltk

packages = [
    'punkt',
    'punkt_tab',
    'stopwords',
    'wordnet',
    'book',
    'brown',
    'universal_tagset',
    'averaged_perceptron_tagger',
    'averaged_perceptron_tagger_eng'

]

for package in packages:
    nltk.download(package)