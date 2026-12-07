import pandas as pd
import os

def transform_dataset(input_csv_path, p_rate_column):
    df = pd.read_csv(input_csv_path)
    new_df = df[['p_rate', p_rate_column]]
    new_df = new_df.transpose()
    new_df.columns = new_df.iloc[0]
    new_df = new_df.drop(new_df.index[0])
    new_df = new_df.reset_index(drop=True)
    return new_df

def calculate_correct_no_alarms_rate(df):
    correct_no_alarms = df['Correct no alarms'].sum()
    false_alarms = df['False alarms'].sum()
    denominator = correct_no_alarms + false_alarms
    if denominator == 0:
        return 0.000
    return float(round(correct_no_alarms / denominator, 3))

def calculate_correct_alarms_rate(df):
    correct_alarms = df['Correct alarms'].sum()
    missed_alarms = df['Missed alarms'].sum()
    denominator = correct_alarms + missed_alarms
    if denominator == 0:
        return 0.000
    return float(round(correct_alarms / denominator, 3))

def calculate_missed_alarms_rate(df):
    correct_alarms = df['Correct alarms'].sum()
    missed_alarms = df['Missed alarms'].sum()
    denominator = correct_alarms + missed_alarms
    if denominator == 0:
        return 0.000
    return float(round(missed_alarms / denominator, 3))

def calculate_false_alarms_rate(df):
    correct_no_alarms = df['Correct no alarms'].sum()
    false_alarms = df['False alarms'].sum()
    denominator = correct_no_alarms + false_alarms
    if denominator == 0:
        return 0.000
    return float(round(false_alarms / denominator, 3))

def calculate_correct_reclassification_rate(df):
    correct_reclassifications = df['correct reclassification'].sum()
    all_alarms = df['All alarms'].sum()
    if all_alarms == 0:
        return 0.000
    return float(round(correct_reclassifications / all_alarms, 3))

def create_metrics_dataframe(df, p_rate, delta, approach):
    correct_no_alarms_rate = calculate_correct_no_alarms_rate(df)
    correct_alarms_rate = calculate_correct_alarms_rate(df)
    missed_alarms_rate = calculate_missed_alarms_rate(df)
    false_alarms_rate = calculate_false_alarms_rate(df)
    correct_reclassification_rate = calculate_correct_reclassification_rate(df)
    all_alarms = df['All alarms'].sum()
    
    # Define columns in the specified order
    columns = [
        "delta",
        "p_rate",
        "All Alarms",
        "Correct No Alarms Rate (%)",
        "Correct Alarms Rate (%)",
        "Missed Alarms Rate (%)",
        "False Alarms Rate (%)",
        "Correct Reclassification Rate (%)"
    ]
    
    # Create row_data with approach, delta, and All Alarms included
    row_data = {
        "delta": delta,
        "p_rate": p_rate,
        "All Alarms": all_alarms,
        "Correct No Alarms Rate (%)": round(correct_no_alarms_rate * 100.0, 3),
        "Correct Alarms Rate (%)": round(correct_alarms_rate * 100.0, 3),
        "Missed Alarms Rate (%)": round(missed_alarms_rate * 100.0, 3),
        "False Alarms Rate (%)": round(false_alarms_rate * 100.0, 3),
        "Correct Reclassification Rate (%)": round(correct_reclassification_rate * 100.0, 3)
    }
    
    return row_data

if __name__ == "__main__":
    # approaches = ["NAPath"]
    # approaches = ["NAP", "NAP_Last_Layer", "NAPath"]
    approaches = ["NAP", "NAP_Last_Layer"]
    delta_values = ['0.8', '0.85', '0.9', '0.95', '1']
    p_rates_values = ['0', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '1']
    
    for approach in approaches:
        # List to collect row_data for this approach
        all_rows = []
        output_file = f"./results_rtsfVGG/res/csv_results/{approach}_all_metrics_combined.csv"
        
        for delta in delta_values:
            for p_rate in p_rates_values:
                csv_file = f"./results_rtsfVGG/res/alarms/{approach}_res_multi_p_delta_{delta}.csv"
                
                # Debugging: Check if input file exists
                if not os.path.exists(csv_file):
                    print(f"Input file does not exist: {csv_file}")
                    continue
                
                df = transform_dataset(csv_file, p_rate)
                row_data = create_metrics_dataframe(df=df, p_rate=p_rate, delta=delta, approach=approach)
                all_rows.append(row_data)
        
        # Create DataFrame from all rows for this approach
        columns = [
            "delta",
            "p_rate",
            "All Alarms",
            "Correct No Alarms Rate (%)",
            "Correct Alarms Rate (%)",
            "Missed Alarms Rate (%)",
            "False Alarms Rate (%)",
            "Correct Reclassification Rate (%)"
        ]
        metrics_df = pd.DataFrame(all_rows, columns=columns)
        
        # Debugging: Print DataFrame content
        print(f"Saving DataFrame to {output_file}:")
        print(metrics_df)
        
        # Ensure output directory exists
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            print(f"Creating output directory: {output_dir}")
            os.makedirs(output_dir)
        
        # Save to CSV
        metrics_df.to_csv(output_file, index=False)
        print(f"File saved: {output_file}")