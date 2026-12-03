import plotnine as p

suite_theme = p.theme_classic() + p.theme(
    # --- Figure Size ---
    figure_size=(6, 4),
    # --- Typography ---
    # Force all text to be true black (default is often dark gray) and sans-serif
    text=p.element_text(family="sans-serif", color="black"),
    plot_title=p.element_text(size=14, face="bold", hjust=0.5),  # Centered, bold title
    # --- Axes ---
    axis_title=p.element_text(size=12, face="bold"),
    axis_text=p.element_text(size=10, color="black"),
    axis_line=p.element_line(color="black", size=1),  # Thicker, robust axis lines
    axis_ticks=p.element_line(color="black", size=1),  # Match tick thickness to axis
    axis_ticks_length=4,
    # --- Legends ---
    legend_title=p.element_text(size=11, face="bold"),
    legend_text=p.element_text(size=10),
    legend_background=p.element_blank(),  # Transparent background
    legend_key=p.element_blank(),  # Removes the grey squares behind legend markers
    # --- Facets (Subplots) ---
    # Standard plotnine uses grey backgrounds for facet labels.
    # White background with a black border looks much more professional in print.
    strip_background=p.element_rect(fill="none", color="black", size=1),
    strip_text=p.element_text(size=11, face="bold"),
    # --- TRANSPARENCY SETTINGS ---
    panel_background=p.element_rect(fill="none", color="none"),
    plot_background=p.element_rect(fill="none", color="none"),
)

# Apply globally
p.theme_set(suite_theme)


# I want my color palette to be consistent whenever I see train/test
# and otherwise just be standard
def generate_dynamic_palette(categories):
    """Generate a color palette with reserved colors for train/test.

    If train or test categories are present, red/blue are reserved for them.
    Otherwise, red/blue become available for general use.

    Args:
        categories (Iterable): Iterable of category label strings.

    Returns:
        Dict[str, str]: Dict mapping category labels to hex color strings.
    """
    train_keys = {"train", "Train", "TRAIN"}
    test_keys = {"test", "Test", "TEST"}

    train_color = "#F8766D"  # Default Red
    test_color = "#00BFC4"  # Default Blue

    # The standard ColorBrewer Set1 fallback (without red/blue)
    fallback_pool = ["#4DAF4A", "#984EA3", "#FF7F00", "#FFFF33", "#A65628", "#F781BF"]

    # 1. Check if ANY variation of train or test is in our data
    has_train = any(cat in train_keys for cat in categories)
    has_test = any(cat in test_keys for cat in categories)

    # 2. Build the available pool based on semantic reservation
    if has_train or has_test:
        # Lock away Red and Blue. Start assigning from Green.
        available_pool = fallback_pool.copy()
    else:
        # Neither are present! We can safely use Red and Blue for whatever this is.
        available_pool = [train_color, test_color] + fallback_pool

    # 3. Assign colors
    final_mapping = {}
    for cat in categories:
        if cat in train_keys:
            final_mapping[cat] = train_color
        elif cat in test_keys:
            final_mapping[cat] = test_color
        else:
            if available_pool:
                final_mapping[cat] = available_pool.pop(0)
            else:
                final_mapping[cat] = "#333333"  # Fallback dark grey

    return final_mapping


class suite_ggplot(p.ggplot):
    """ggplot subclass that auto-generates a color palette from the data.

    Inspects the DataFrame for fill/color mappings and applies a
    consistent palette, reserving red/blue for train/test categories.
    """

    def __init__(self, data=None, mapping=None, **kwargs):
        super().__init__(data, mapping, **kwargs)

        categories = set()

        # 1. Inspect the DataFrame to find out exactly what categories we are plotting
        if self.data is not None and self.mapping is not None:
            # Look at whatever column is mapped to 'fill' or 'color'
            for aes_type in ["fill", "color"]:
                if aes_type in self.mapping:
                    col_name = str(self.mapping[aes_type]).strip("'\"")
                    if col_name in self.data.columns:
                        # Extract all unique categories from that column
                        unique_cats = self.data[col_name].dropna().unique()
                        categories.update(unique_cats)

        # 2. If we successfully found categories, generate and inject the precise palette
        if categories:
            color_dict = generate_dynamic_palette(categories)
            self += p.scale_fill_manual(values=color_dict)
            self += p.scale_color_manual(values=color_dict)
