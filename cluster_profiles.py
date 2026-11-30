
import pandas as pd


def create_cluster_profiles(df):

    profiles = (
        df.groupby("Cluster")[
            [
                "Annual Income (k$)",
                "Spending Score (1-100)"
            ]
        ]
        .mean()
        .reset_index()
    )

    profiles["Segment"] = ""

    for index, row in profiles.iterrows():

        income = row["Annual Income (k$)"]
        spending = row["Spending Score (1-100)"]

        # High income + high spending
        if income >= 70 and spending >= 60:
            segment = "Premium Customer"

        # Low income + high spending
        elif income < 40 and spending >= 60:
            segment = "High Potential Customer"

        # High income + low spending
        elif income >= 70 and spending < 40:
            segment = "High-Income Low-Spending Customer"

        # Low income + low spending
        elif income < 40 and spending < 40:
            segment = "Budget Customer"

        # Moderate income and spending
        else:
            segment = "Regular Shopper"

        profiles.loc[index, "Segment"] = segment

    return profiles


def get_segment_name(df, cluster_id):

    profiles = create_cluster_profiles(df)

    result = profiles[
        profiles["Cluster"] == cluster_id
    ]

    if not result.empty:
        return result.iloc[0]["Segment"]

    return "Unknown Segment"


if __name__ == "__main__":

    import joblib

    df = pd.read_csv("mall_customers.csv")

    kmeans = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")

    features = [
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    df["Cluster"] = kmeans.predict(
        scaler.transform(df[features])
    )

    print("\nUPDATED CLUSTER PROFILES\n")

    print(
        create_cluster_profiles(df).to_string(index=False)
    )

    customer = pd.DataFrame(
        [[68, 68]],
        columns=features
    )

    cluster_id = int(
        kmeans.predict(
            scaler.transform(customer)
        )[0]
    )

    print("\nTEST CUSTOMER")
    print("Income:", 68)
    print("Spending:", 68)
    print("Predicted Cluster:", cluster_id)
    print("Predicted Segment:", get_segment_name(df, cluster_id))
