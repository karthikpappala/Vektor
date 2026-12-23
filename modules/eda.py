"""Correlation summaries for the overview and AI context."""
def get_strong_correlations(df, columns, threshold=0.8):
    correlation = df[columns].corr()
    pairs = []
    for index, first in enumerate(columns):
        for second in columns[index + 1:]:
            value = correlation.at[first, second]
            if abs(value) >= threshold:
                pairs.append((first, second, round(value, 3)))
    return sorted(pairs, key=lambda pair: abs(pair[2]), reverse=True)
