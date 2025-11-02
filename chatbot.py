import nltk
from sklearn.feature_extraction.text import CountVectorizer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords  # ← you need to import this module
from sklearn . feature_extraction . text import TfidfTransformer


nltk.download('punkt')
nltk.download('stopwords')

def userInputToVector():
    user_input = input("Hello, what is your name? ")

    
    text_tokens = word_tokenize(user_input)

    
    tokens_without_sw = [word.lower() for word in text_tokens if word.lower() not in stopwords.words('english')]

    
    filtered_sentence = " ".join(tokens_without_sw)
    countVector=CountVectorizer()
    
    vectoredFiltered_sentence = countVector.fit_transform([filtered_sentence])
    print("\n",filtered_sentence)
    print(countVector)
    print("\n",vectoredFiltered_sentence)
    print("\n",vectoredFiltered_sentence.toarray())
    
    

    return vectoredFiltered_sentence

def vectorWeighting(userInputVector):
    weightedVector = TfidfTransformer(use_idf = True , sublinear_tf = True).fit_transform(userInputVector)
    print("\n",weightedVector.toarray())
    print("\n",weightedVector)
    return weightedVector

vectorWeighting(userInputToVector())