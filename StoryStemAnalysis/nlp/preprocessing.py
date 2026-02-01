import re
import nltk
from nltk.corpus import stopwords
import pandas as pd

def get_child_dialogue(text):
    """
    Extracts only the child's dialogue from a transcript, removing therapist lines.

    Args:
        text (str): The input transcript text.

    Returns:
        str: The concatenated child dialogue lines.
    """
    cleaned_text = re.sub(r'^T:.*$', '', text, flags=re.MULTILINE)
    return ' '.join([line.strip() for line in cleaned_text.split('\n') if line.startswith('Ç:')])

def remove_stopwords(text, stop_words):
    """
    Removes stopwords from a given text.

    Args:
        text (str): The input text.
        stop_words (set): Set of stopwords to remove.

    Returns:
        str: Text with stopwords removed.
    """
    stop_words = set(stop_words)
    words = text.split()
    return ' '.join([word for word in words if word not in stop_words])

def clean_text_series(X):
    """
    Cleans a pandas Series of text data by extracting child dialogue, lowercasing, removing brackets, digits, speaker tags, punctuation, and stopwords.

    Args:
        X (pd.Series): Series of text data.

    Returns:
        pd.Series: Cleaned text data.
    """
    nltk.download('stopwords')
    stop_words = set(stopwords.words('turkish'))
    stop_words.add("hıhı")

    X = X.apply(get_child_dialogue)
    X = X.str.lower()
    X = X.str.replace(r'\[.*?\]', '', regex=True)
    X = X.str.replace(r'\d+', '', regex=True)
    X = X.str.replace(r'[t|ç]:', '', regex=True)
    X = X.str.replace(r'[^\w\s]', '', regex=True)
    X = X.apply(lambda x: remove_stopwords(x, stop_words))
    return X


def main():
    """
    Loads a CSV file, cleans the 'text' column, and saves the cleaned data to a new CSV file.
    """
    input_path = "Data/data.csv"
    output_path = "Data/data.csv"
    column_to_clean = "text"

    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    print(f"Cleaning column: {column_to_clean}")
    df[f"{column_to_clean}_cleaned"] = clean_text_series(df[column_to_clean])
    print(f"Saving cleaned data to {output_path}...")
    df.to_csv(output_path, index=False)
    print("Done.")

if __name__ == "__main__":
    main()
