import pandas as pd
import os
import numpy as np

def transform_dataset(input_csv_path, p_rate_column):
    df = pd.read_csv(input_csv_path, index_col=0)
    new_df = df[p_rate_column].to_frame().transpose()
    new_df.columns = [col.strip() for col in new_df.columns]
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

def accuracy(TP, FP, FN, TN):
    A = TP + TN + FP + FN
    if A == 0:
        return 0
    return (TP + TN) / A

def MCC(TP, FP, FN, TN):
    A = np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    if A == 0:
        return 0
        
    return ((TP * TN) - (FP * FN)) / A

def FPR(TP, FP, FN, TN):
    A = FP + TN
    if A == 0:
        return 0
    return FP / A

def FNR(TP, FP, FN, TN):
    A = TP + FN
    if A == 0:
        return 0
    return FN / A

def Precision(TP, FP, FN, TN):
    A = TP + FP
    if A == 0:
        return 0
    return TP / A

def Recall(TP, FP, FN, TN):
    A = TP + FN
    if A == 0:
        return 0
    return TP / A

def Micro_F1(TP, FP, FN, TN):
    A = 2 * TP + FP + FN
    if A == 0:
        return 0
    return 2 * TP / A

def get_new_metrics_dataframe(df, p_rate, delta, approach, TP, FP, FN, TN, CorrectReclassification):
    NumberImages = int(TP + FP + FN + TN)
    acc = accuracy(TP, FP, FN, TN)
    mcc_val = MCC(TP, FP, FN, TN)
    fpr_val = FPR(TP, FP, FN, TN)
    fnr_val = FNR(TP, FP, FN, TN)
    precision_val = Precision(TP, FP, FN, TN)
    recall_val = Recall(TP, FP, FN, TN)
    micro_f1_val = Micro_F1(TP, FP, FN, TN)
    all_alarms = df['All alarms'].iloc[0]

    row_data = {
        "delta": delta,
        "p_rate": p_rate,
        "Number of images": NumberImages,
        "All Alarms": all_alarms,
        "Correct Alarms (TP)": TP,
        "Correct reclassification": CorrectReclassification,
        "False alarms (FP)": FP,
        "Missed alarms (FN)": FN,
        "Correct no alarms (TN)": TN,
        "Accuracy": round(acc * 100.0, 3),
        "MCC": mcc_val,
        "False possitive rate (FPR)": fpr_val,
        "False negative rate (FNR)": fnr_val,
        "Precision": round(precision_val * 100.0, 3),
        "Recall": round(recall_val * 100.0, 3),
        "Micro-F1": round(micro_f1_val * 100.0, 3)
    }
    
    return row_data



def main():
    approaches = ["NAP", "NAP_Last_Layer"]
    # approaches = ["NAP", "NAPath", "NAP_Last_Layer"]
    delta_values = ['0.8', '0.85', '0.9', '0.95']
    p_rates_values_derived = ['0', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7','0.8','0.9']
    p_rates_values_all = ['0', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7','0.8','0.9']

    # calcul des métriques
    for approach in approaches:
        all_rows = []
        output_file = f"./results_GTSRB/res/csv_results/{approach}_derived_metrics_combined.csv"

        for delta in delta_values:
            for p_rate in p_rates_values_derived:
                csv_file = f"./results_GTSRB/res/alarms/{approach}_res_multi_p_delta_{delta}.csv"

                if not os.path.exists(csv_file):
                    print(f"Input file does not exist: {csv_file}")
                    continue

                df = transform_dataset(csv_file, p_rate)

                TP = float(df.loc[0, "Correct alarms"])
                FP = float(df.loc[0, "False alarms"])
                FN = float(df.loc[0, "Missed alarms"])
                TN = float(df.loc[0, "Correct no alarms"])
                CorrectReclassification = float(df.loc[0, "correct reclassification"])

                row_data = get_new_metrics_dataframe(df, p_rate, delta, approach,
                                                     TP, FP, FN, TN, CorrectReclassification)
                all_rows.append(row_data)

        metrics_df = pd.DataFrame(all_rows)
        print(f"Saving DataFrame to {output_file}:")
        print(metrics_df)

        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        metrics_df.to_csv(output_file, index=False)
        print(f"File saved: {output_file}")

    # calcul des taux
    for approach in approaches:
        all_rows = []
        output_file = f"./results_GTSRB/res/csv_results/{approach}_all_metrics_combined.csv"

        for delta in delta_values:
            for p_rate in p_rates_values_all:
                csv_file = f"./results_GTSRB/res/alarms/{approach}_res_multi_p_delta_{delta}.csv"

                if not os.path.exists(csv_file):
                    print(f"Input file does not exist: {csv_file}")
                    continue

                df = transform_dataset(csv_file, p_rate)
                row_data = create_metrics_dataframe(df=df, p_rate=p_rate, delta=delta, approach=approach)
                all_rows.append(row_data)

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

        print(f"Saving DataFrame to {output_file}:")
        print(metrics_df)

        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        metrics_df.to_csv(output_file, index=False)
        print(f"File saved: {output_file}")

if __name__ == "__main__":
    main()

