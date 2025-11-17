import splitfolders

input_folder = r"C:\Mile Stone-3\Project-33\dataset\stages"
output_folder = r"C:\Mile Stone-3\Project-33\Final_Data"

splitfolders.ratio(input_folder, output=output_folder, seed=42, ratio=(.8, .1, .1))
