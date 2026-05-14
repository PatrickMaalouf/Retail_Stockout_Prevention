import pandas as pd
import os
import gc  # Garbage Collector

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')

def split_train_by_year():
    print("--- Splitting train.csv by Year ---")
    
    source_path = os.path.join(RAW_DATA_DIR, 'train.csv')
    
    # We define types to use less memory
    dtypes = {
        'id': 'int32',
        'item_nbr': 'int32',
        'store_nbr': 'int8',
        'unit_sales': 'float32',
        'onpromotion': 'object'
    }
    
    # Process 2 million rows at a time
    chunk_size = 2_000_000
    
    # We keep track of which years we have started writing to
    # so we know when to include the header (column names)
    initialized_years = set()
    
    csv_reader = pd.read_csv(
        source_path, 
        dtype=dtypes, 
        parse_dates=['date'], 
        chunksize=chunk_size
    )
    
    total_processed = 0
    
    print(f"Reading {source_path}...")
    
    for i, chunk in enumerate(csv_reader):
        # Create a 'year' column to group by
        chunk['year'] = chunk['date'].dt.year
        
        # Group the chunk by year and save to separate files
        for year, year_group in chunk.groupby('year'):
            output_file = os.path.join(PROCESSED_DATA_DIR, f'train_{year}.csv')
            
            # Determine if we need to write the header
            header = False
            if year not in initialized_years:
                header = True
                initialized_years.add(year)
                mode = 'w' # Write new file
            else:
                mode = 'a' # Append to existing file
            
            # Drop the helper 'year' column before saving
            year_group = year_group.drop(columns=['year'])
            
            # Save
            year_group.to_csv(output_file, index=False, header=header, mode=mode)
        
        total_processed += len(chunk)
        print(f"Processed Chunk {i+1} (Total rows: {total_processed})...")
        
        # Clean memory
        del chunk
        gc.collect()

    print("SUCCESS: Split complete. Check your data/processed/ folder.")

if __name__ == "__main__":
    # Ensure processed folder exists
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    split_train_by_year()