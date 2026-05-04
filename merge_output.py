import json
import argparse

# Function to merge JSON files
def merge_json_files(prediction_json, semantic_json, output_json):
    # Load the testing phase JSON file
    with open(prediction_json, 'r') as f:
        prediction_data = json.load(f)

    # Load the second JSON file with the semantic statistics
    with open(semantic_json, 'r') as f:
        semantic_data = json.load(f)

    # Merge the two dictionaries
    merged_data = []

    # Iterate over the prediction_data and add the semantic statistics to it
    for result in prediction_data:
        image_name = result.get("image_path").split("/")[-1]  # Replace with the actual key for image names
        if image_name and image_name in semantic_data:
            # Add the semantic statistics to each result
            result['semantic_statistic'] = semantic_data[image_name]
        else:
            result['semantic_statistic'] = {}

        merged_data.append(result)
    # Save the merged data to a new JSON file
    with open(output_json, 'w') as f:
        json.dump(merged_data, f, indent=4)

    print(f"Merge completed and saved to '{output_json}'.")

# Set up argument parser
def parse_args():
    parser = argparse.ArgumentParser(description="Merge two JSON files: prediction results and semantic statistics.")
    #parser.add_argument('--prediction_json', type=str, default='./predictions_results.json', help="Path to the prediction results JSON file")
    #parser.add_argument('--semantic_json', type=str, default='./statistic.json', help="Path to the semantic statistics JSON file")
    #parser.add_argument('--output_json', type=str, default='./final_statistic_output.json', help="Path to the output merged JSON file")
    parser.add_argument('--prediction_json', type=str, default='/mnt/mmlab2024nas/danh/human-perception-place-pulse/output/svi_mapilary/predictions_svi_mapilary.json', help="Path to the prediction results JSON file")
    parser.add_argument('--semantic_json', type=str, default='/mmlabworkspace/WorkSpaces/danhnt/InstMask2Image/OneFormer/place_pulse/semantic_inference/svi_mapilary_statistic.json', help="Path to the semantic statistics JSON file")
    parser.add_argument('--output_json', type=str, default='./final_statistic_output_svi_mapilary.json', help="Path to the output merged JSON file")
    return parser.parse_args()

# Main execution
if __name__ == '__main__':
    args = parse_args()
    merge_json_files(args.prediction_json, args.semantic_json, args.output_json)
