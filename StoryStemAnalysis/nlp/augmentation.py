import time
import torch
from transformers import MarianMTModel, MarianTokenizer
import pandas as pd

def back_translate(text, source_lang="tr", target_lang="en", device="cpu"):
    """
    Performs back translation for a given text using MarianMT models.
    Translates the text from source_lang to target_lang and then back to source_lang.

    Args:
        text (str): The input text to be back translated.
        source_lang (str): Source language code (default: 'tr').
        target_lang (str): Target language code (default: 'en').
        device (str): Device to run the models on ('cpu' or 'cuda').

    Returns:
        str: The back translated text. If an error occurs, returns the original text.
    """
    try:
        forward_model = f"Helsinki-NLP/opus-mt-{source_lang}-{target_lang}" # If using mt-tc-big for backward, don't forget to add it
        backward_model = f"Helsinki-NLP/opus-mt-tc-big-{target_lang}-{source_lang}"

        tokenizer_fwd = MarianTokenizer.from_pretrained(forward_model)
        model_fwd = MarianMTModel.from_pretrained(forward_model).to(device)
        tokenizer_bwd = MarianTokenizer.from_pretrained(backward_model)
        model_bwd = MarianMTModel.from_pretrained(backward_model).to(device)

        inputs = tokenizer_fwd(text, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            translated = model_fwd.generate(**inputs)
        intermediate = tokenizer_fwd.decode(translated[0], skip_special_tokens=True)

        inputs = tokenizer_bwd(intermediate, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            back_translated = model_bwd.generate(**inputs)
        return tokenizer_bwd.decode(back_translated[0], skip_special_tokens=True)

    except Exception as e:
        print(f"Back translation error: {e}")
        return text

def back_translate_dataframe(df, columns, source_lang="tr", target_lang="en"): # Add translated texts as a new column in the DataFrame
    """
    Applies back translation to specified columns in a DataFrame and adds the results as new columns.

    Args:
        df (pd.DataFrame): Input DataFrame containing text columns.
        columns (list): List of column names to apply back translation to.
        source_lang (str): Source language code (default: 'tr').
        target_lang (str): Target language code (default: 'en').

    Returns:
        pd.DataFrame: DataFrame with additional columns containing back translated texts.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df_copy = df.copy()
    for col in columns:
        new_col = f"{col}_bt"
        df_copy[new_col] = df[col].apply(lambda x: back_translate(x, source_lang, target_lang, device))
        time.sleep(0.5)
    return df_copy


def main():
    """
    Loads a CSV file, applies back translation to the 'text' column, and saves the augmented DataFrame.
    """
    input_path = "Data/data.csv"
    output_path = "Data/data.csv"
    column_to_augment = ["text"]

    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    print("Applying back translation to column(s):", column_to_augment)
    df_aug = back_translate_dataframe(df, column_to_augment)
    print(f"Saving augmented data to {output_path}...")
    df_aug.to_csv(output_path, index=False)
    print("Done.")

if __name__ == "__main__":
    main()
