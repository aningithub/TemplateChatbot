import nltk
from sklearn.feature_extraction.text import CountVectorizer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords  # ← you need to import this module



def userinput():
    user_input = input("Hello, what is your name? ")

    # Tokenise the input text
    text_tokens = word_tokenize(user_input)

    # Remove stopwords and lowercase all tokens
    tokens_without_sw = [word.lower() for word in text_tokens if word.lower() not in stopwords.words('english')]

    # Join the filtered words back into a sentence
    filtered_sentence = " ".join(tokens_without_sw)

    return filtered_sentence

print(userinput())