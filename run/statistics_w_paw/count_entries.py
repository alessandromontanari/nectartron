import pandas as pd


def count_number_of_entries(csv_path, column_name, input_string):
    """
    Count number of entries with input_string in rows of column_name.

    Parameters:
    -----------
    csv_path : str
        Path to the CSV file.
    column_name : str
        Name of the column containing strings to compare against.
    input_string : str
        The input string to compare with each row's string.

    Returns:
    --------
    int
        Total count.
    """
    # Read the CSV file
    df = pd.read_csv(csv_path)

    # Check if column exists
    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' not found in CSV file. Available columns: {list(df.columns)}")

    chosen_column = df[column_name].to_list()
    filtered_column = [str(val) for val in chosen_column if input_string in str(val)]

    return len(filtered_column)
