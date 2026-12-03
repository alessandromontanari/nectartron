import pandas as pd


def count_number_of_entries(csv_path, column_name, input_string):
    """
    Count number of entries with input_string in rows of column_name.

    Performs case-insensitive substring matching.

    Parameters:
    -----------
    csv_path : str
        Path to the CSV file.
    column_name : str
        Name of the column containing strings to compare against.
    input_string : str
        The substring to search for in each row (case-insensitive).

    Returns:
    --------
    int
        Total count of matching entries.

    Raises:
    -------
    ValueError
        If column_name is not found in the CSV file.
    """
    df = pd.read_csv(csv_path)

    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' not found in CSV file. Available columns: {list(df.columns)}")

    # Use pandas string contains for case-insensitive matching, handle NaN
    matches = df[column_name].astype(str).str.contains(input_string, case=False, na=False)
    return int(matches.sum())


def count_entries_after_date(csv_path, date_column, input_date):
    """
    Count number of entries with dates after the input_date in the specified column.

    Parameters:
    -----------
    csv_path : str
        Path to the CSV file.
    date_column : str
        Name of the column containing date strings to compare against.
    input_date : str
        The input date string (e.g., '2026-07-09', 'Jul 9 2026', '09/07/2026').

    Returns:
    --------
    int
        Total count of entries with dates after input_date.

    Raises:
    -------
    ValueError
        If date_column is not found in CSV file or if input_date cannot be parsed.
    """
    df = pd.read_csv(csv_path)

    if date_column not in df.columns:
        raise ValueError(f"Column '{date_column}' not found in CSV file. Available columns: {list(df.columns)}")

    # Parse the date column to datetime
    df['parsed_date'] = pd.to_datetime(df[date_column], errors='coerce')
    
    # Parse input_date to datetime
    try:
        input_datetime = pd.to_datetime(input_date)
    except Exception as e:
        raise ValueError(f"Could not parse input_date '{input_date}': {e}")

    # Filter entries after the input date
    filtered_df = df[df['parsed_date'] > input_datetime]
    
    return len(filtered_df)


def count_entries_before_date(csv_path, date_column, input_date):
    """
    Count number of entries with dates before the input_date in the specified column.

    Parameters:
    -----------
    csv_path : str
        Path to the CSV file.
    date_column : str
        Name of the column containing date strings to compare against.
    input_date : str
        The input date string (e.g., '2026-07-09', 'Jul 9 2026', '09/07/2026').

    Returns:
    --------
    int
        Total count of entries with dates before input_date.

    Raises:
    -------
    ValueError
        If date_column is not found in CSV file or if input_date cannot be parsed.
    """
    df = pd.read_csv(csv_path)

    if date_column not in df.columns:
        raise ValueError(f"Column '{date_column}' not found in CSV file. Available columns: {list(df.columns)}")

    # Parse the date column to datetime
    df['parsed_date'] = pd.to_datetime(df[date_column], errors='coerce')
    
    # Parse input_date to datetime
    try:
        input_datetime = pd.to_datetime(input_date)
    except Exception as e:
        raise ValueError(f"Could not parse input_date '{input_date}': {e}")

    # Filter entries before the input date
    filtered_df = df[df['parsed_date'] < input_datetime]
    
    return len(filtered_df)


def filter_entries_after_date(csv_path, date_column, input_date):
    """
    Filter and return entries with dates after the input_date.

    Parameters:
    -----------
    csv_path : str
        Path to the CSV file.
    date_column : str
        Name of the column containing date strings to compare against.
    input_date : str
        The input date string (e.g., '2026-07-09', 'Jul 9 2026', '09/07/2026').

    Returns:
    --------
    pandas.DataFrame
        DataFrame containing only entries with dates after input_date.

    Raises:
    -------
    ValueError
        If date_column is not found in CSV file or if input_date cannot be parsed.
    """
    df = pd.read_csv(csv_path)

    if date_column not in df.columns:
        raise ValueError(f"Column '{date_column}' not found in CSV file. Available columns: {list(df.columns)}")

    # Parse the date column to datetime
    df['parsed_date'] = pd.to_datetime(df[date_column], errors='coerce')
    
    # Parse input_date to datetime
    try:
        input_datetime = pd.to_datetime(input_date)
    except Exception as e:
        raise ValueError(f"Could not parse input_date '{input_date}': {e}")

    # Filter and return entries after the input date
    return df[df['parsed_date'] > input_datetime].drop(columns=['parsed_date'])


def filter_entries_before_date(csv_path, date_column, input_date):
    """
    Filter and return entries with dates before the input_date.

    Parameters:
    -----------
    csv_path : str
        Path to the CSV file.
    date_column : str
        Name of the column containing date strings to compare against.
    input_date : str
        The input date string (e.g., '2026-07-09', 'Jul 9 2026', '09/07/2026').

    Returns:
    --------
    pandas.DataFrame
        DataFrame containing only entries with dates before input_date.

    Raises:
    -------
    ValueError
        If date_column is not found in CSV file or if input_date cannot be parsed.
    """
    df = pd.read_csv(csv_path)

    if date_column not in df.columns:
        raise ValueError(f"Column '{date_column}' not found in CSV file. Available columns: {list(df.columns)}")

    # Parse the date column to datetime
    df['parsed_date'] = pd.to_datetime(df[date_column], errors='coerce')
    
    # Parse input_date to datetime
    try:
        input_datetime = pd.to_datetime(input_date)
    except Exception as e:
        raise ValueError(f"Could not parse input_date '{input_date}': {e}")

    # Filter and return entries before the input date
    return df[df['parsed_date'] < input_datetime].drop(columns=['parsed_date'])


def count_entries_by_category_after_date(csv_path, category_column, category_value, date_column, input_date):
    """
    Count entries matching a category AND with dates after the input_date.

    Parameters:
    -----------
    csv_path : str
        Path to the CSV file.
    category_column : str
        Name of the column containing category strings (e.g., 'Category').
    category_value : str
        The category value to filter by (e.g., 'DataRun'). Case-insensitive.
    date_column : str
        Name of the column containing date strings.
    input_date : str
        The input date string (e.g., '2026-07-09', 'Jul 9 2026', '09/07/2026').

    Returns:
    --------
    int
        Total count of entries matching category and with dates after input_date.

    Raises:
    -------
    ValueError
        If category_column or date_column is not found in CSV file, or if input_date cannot be parsed.
    """
    df = pd.read_csv(csv_path)

    if category_column not in df.columns:
        raise ValueError(f"Category column '{category_column}' not found. Available: {list(df.columns)}")
    if date_column not in df.columns:
        raise ValueError(f"Date column '{date_column}' not found. Available: {list(df.columns)}")

    # Filter by category
    category_filtered = df[df[category_column].astype(str).str.contains(category_value, case=False, na=False)]

    # Parse the date column to datetime
    category_filtered['parsed_date'] = pd.to_datetime(category_filtered[date_column], errors='coerce')
    
    # Parse input_date to datetime
    try:
        input_datetime = pd.to_datetime(input_date)
    except Exception as e:
        raise ValueError(f"Could not parse input_date '{input_date}': {e}")

    # Filter entries after the input date
    filtered_df = category_filtered[category_filtered['parsed_date'] > input_datetime]
    
    return len(filtered_df)


def count_entries_by_category_before_date(csv_path, category_column, category_value, date_column, input_date):
    """
    Count entries matching a category AND with dates before the input_date.

    Parameters:
    -----------
    csv_path : str
        Path to the CSV file.
    category_column : str
        Name of the column containing category strings (e.g., 'Category').
    category_value : str
        The category value to filter by (e.g., 'DataRun'). Case-insensitive.
    date_column : str
        Name of the column containing date strings.
    input_date : str
        The input date string (e.g., '2026-07-09', 'Jul 9 2026', '09/07/2026').

    Returns:
    --------
    int
        Total count of entries matching category and with dates before input_date.

    Raises:
    -------
    ValueError
        If category_column or date_column is not found in CSV file, or if input_date cannot be parsed.
    """
    df = pd.read_csv(csv_path)

    if category_column not in df.columns:
        raise ValueError(f"Category column '{category_column}' not found. Available: {list(df.columns)}")
    if date_column not in df.columns:
        raise ValueError(f"Date column '{date_column}' not found. Available: {list(df.columns)}")

    # Filter by category
    category_filtered = df[df[category_column].astype(str).str.contains(category_value, case=False, na=False)]

    # Parse the date column to datetime
    category_filtered['parsed_date'] = pd.to_datetime(category_filtered[date_column], errors='coerce')
    
    # Parse input_date to datetime
    try:
        input_datetime = pd.to_datetime(input_date)
    except Exception as e:
        raise ValueError(f"Could not parse input_date '{input_date}': {e}")

    # Filter entries before the input date
    filtered_df = category_filtered[category_filtered['parsed_date'] < input_datetime]
    
    return len(filtered_df)


def filter_entries_by_category_after_date(csv_path, category_column, category_value, date_column, input_date):
    """
    Filter and return entries matching a category AND with dates after the input_date.

    Parameters:
    -----------
    csv_path : str
        Path to the CSV file.
    category_column : str
        Name of the column containing category strings (e.g., 'Category').
    category_value : str
        The category value to filter by (e.g., 'DataRun'). Case-insensitive.
    date_column : str
        Name of the column containing date strings.
    input_date : str
        The input date string (e.g., '2026-07-09', 'Jul 9 2026', '09/07/2026').

    Returns:
    --------
    pandas.DataFrame
        DataFrame containing entries matching category and with dates after input_date.

    Raises:
    -------
    ValueError
        If category_column or date_column is not found in CSV file, or if input_date cannot be parsed.
    """
    df = pd.read_csv(csv_path)

    if category_column not in df.columns:
        raise ValueError(f"Category column '{category_column}' not found. Available: {list(df.columns)}")
    if date_column not in df.columns:
        raise ValueError(f"Date column '{date_column}' not found. Available: {list(df.columns)}")

    # Filter by category
    category_filtered = df[df[category_column].astype(str).str.contains(category_value, case=False, na=False)]

    # Parse the date column to datetime
    category_filtered['parsed_date'] = pd.to_datetime(category_filtered[date_column], errors='coerce')
    
    # Parse input_date to datetime
    try:
        input_datetime = pd.to_datetime(input_date)
    except Exception as e:
        raise ValueError(f"Could not parse input_date '{input_date}': {e}")

    # Filter entries after the input date and drop the temporary column
    result = category_filtered[category_filtered['parsed_date'] > input_datetime].drop(columns=['parsed_date'])
    return result


def filter_entries_by_category_before_date(csv_path, category_column, category_value, date_column, input_date):
    """
    Filter and return entries matching a category AND with dates before the input_date.

    Parameters:
    -----------
    csv_path : str
        Path to the CSV file.
    category_column : str
        Name of the column containing category strings (e.g., 'Category').
    category_value : str
        The category value to filter by (e.g., 'DataRun'). Case-insensitive.
    date_column : str
        Name of the column containing date strings.
    input_date : str
        The input date string (e.g., '2026-07-09', 'Jul 9 2026', '09/07/2026').

    Returns:
    --------
    pandas.DataFrame
        DataFrame containing entries matching category and with dates before input_date.

    Raises:
    -------
    ValueError
        If category_column or date_column is not found in CSV file, or if input_date cannot be parsed.
    """
    df = pd.read_csv(csv_path)

    if category_column not in df.columns:
        raise ValueError(f"Category column '{category_column}' not found. Available: {list(df.columns)}")
    if date_column not in df.columns:
        raise ValueError(f"Date column '{date_column}' not found. Available: {list(df.columns)}")

    # Filter by category
    category_filtered = df[df[category_column].astype(str).str.contains(category_value, case=False, na=False)]

    # Parse the date column to datetime
    category_filtered['parsed_date'] = pd.to_datetime(category_filtered[date_column], errors='coerce')
    
    # Parse input_date to datetime
    try:
        input_datetime = pd.to_datetime(input_date)
    except Exception as e:
        raise ValueError(f"Could not parse input_date '{input_date}': {e}")

    # Filter entries before the input date and drop the temporary column
    result = category_filtered[category_filtered['parsed_date'] < input_datetime].drop(columns=['parsed_date'])
    return result
