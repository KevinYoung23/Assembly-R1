import random
import numpy as np

random.seed(42)

# get the part ids in the tracklets for a given frame
def get_part_ids(tracklets_path, frame):
    tracklets = np.loadtxt(tracklets_path, delimiter=' ')
    current_frame_tracklets = tracklets[tracklets[:, 5].astype(int) == int(frame)]
    current_frame_part_ids = current_frame_tracklets[:, 4].astype(int)
    return sorted(current_frame_part_ids, reverse=False)
    
# check if there are repeated part ids in the current frame
def check_repeated_part_ids(current_frame_part_ids): 
    # determine if there are repeated ids
    unique_part_ids = set(current_frame_part_ids)
    has_repeated_ids = len(unique_part_ids) < len(current_frame_part_ids)
    
    return has_repeated_ids

def check_frame_validity(tracklets_path, frame, expected_part_ids):
    """
    Check if the tracking results for a given frame are valid.
    Args:
        tracklets_path (str): Path to the tracklets file.
        frame (int): The frame number to check.
        expected_part_ids (list): The expected part IDs for the frame.
    Returns:
        tuple: A tuple containing a boolean indicating if the frame is valid and a dictionary mapping part IDs to their expected values.
    """
    current_frame_part_ids = get_part_ids(tracklets_path, frame)
    has_repeated_ids = check_repeated_part_ids(current_frame_part_ids)
    # print(current_frame_part_ids, expected_part_ids, has_repeated_ids)
    # exit()
   
    if has_repeated_ids:
        part_ids_match_dict = {pid: -100 for pid in current_frame_part_ids}
        return False, part_ids_match_dict, '0'
    else:
        # case 1: current frame part ids match expected part ids
        if current_frame_part_ids == expected_part_ids:
            part_ids_match_dict = {pid: pid for pid in current_frame_part_ids}
            return True, part_ids_match_dict, '1'
        # case 2: current frame part ids have one extra part id, and one missing part id, same length
        elif len(set(current_frame_part_ids).difference(expected_part_ids)) == 1 and len(set(expected_part_ids)) == len(set(current_frame_part_ids)):
            missing_part_id = set(expected_part_ids).difference(current_frame_part_ids).pop()
            extra_part_id = set(current_frame_part_ids).difference(expected_part_ids).pop()
            part_ids_match_dict = {pid: pid for pid in current_frame_part_ids if pid != extra_part_id}
            part_ids_match_dict[extra_part_id] = missing_part_id
            return True, part_ids_match_dict, '2'
        # case 3: current frame part ids have no extra part id, but maybe one or more than one missing part id
        elif len(set(expected_part_ids).difference(current_frame_part_ids)) >= 1:
            # if no extra bit
            if len(set(current_frame_part_ids).difference(expected_part_ids)) == 0:
                part_ids_match_dict = {pid: pid for pid in current_frame_part_ids}
                return True, part_ids_match_dict, '3'
            # if there are extra bit(s)
            else:
                part_ids_match_dict = {pid: -100 for pid in current_frame_part_ids}
                return False, part_ids_match_dict, '4'
        else:
            return False, {pid: -100 for pid in current_frame_part_ids}, '5'

# validate the return dict from check_frame_validity function
def validate_part_ids_match_dict(part_ids_match_dict, expected_part_ids, validity):
    if validity:
        for key, value in part_ids_match_dict.items():
            if value not in expected_part_ids or value == -100:
                raise ValueError(f"Invalid part ID mapping: {key} -> {value}. Expected part IDs: {expected_part_ids}")
            
# match the displayed part ids with the expected part ids
def match_part_ids(display_tracklet_match_dict, tracklet_actual_match_dict):
    match_dict = {}
    inverse_match_dict = {}
    for display_part_id, tracklet_part_id in display_tracklet_match_dict.items():
        if tracklet_part_id in tracklet_actual_match_dict:
            actual_part_id = tracklet_actual_match_dict[tracklet_part_id]
            match_dict[display_part_id] = actual_part_id
            inverse_match_dict[actual_part_id] = display_part_id
        else:
            raise ValueError(f"Tracklet part ID {tracklet_part_id} not found in actual match dict.")
    return match_dict, inverse_match_dict
            
# find missing parts based on the part_ids_match_dict and the expected_part_ids
def find_missing_parts(part_ids_match_dict, expected_part_ids):
    missing_parts = []
    matched_part_set = set(part_ids_match_dict.values())
    for expected_part in expected_part_ids:
        if expected_part not in matched_part_set:
            missing_parts.append(expected_part)
    return missing_parts
    

# return the current action, a list of previous action, and a list of following action
def search_action(annotations, frame):
    current_action = None
    previous_actions = []
    following_actions = []
    
    for annotation in annotations:
        label = annotation['label']
        segment = annotation['segment']
        start, end = segment
        if start <= frame <= end:
            current_action = label
        elif end < frame:
            previous_actions.append(label)
        elif start > frame:
            following_actions.append(label)
    
    # assert current_action is not None, f"No action found for frame {frame}"
    # assert len(previous_actions) + len(following_actions) + 1 == len(annotations), \
    #     f"Total actions {len(annotations)} does not match with current action {current_action}, previous actions {len(previous_actions)}, and following actions {len(following_actions)}"
    
    return current_action, previous_actions, following_actions

# check if the installation is completed
def is_complete(following_actions, category):
    completed = False
    if category == 'Shelf Drawer':
        non_assembly_actions = ['position the drawer right side up', 'other', 'NA']
    elif category == 'Coffee Table':
        non_assembly_actions = ['flip table', 'rotate table', 'push table', 'other', 'NA']
    elif category == 'Side Table':
        non_assembly_actions = ['flip table', 'rotate table', 'push table', 'other', 'NA']
    elif category == 'TV Bench':
        non_assembly_actions = ['flip table', 'rotate table', 'push table', 'other', 'NA']
    else: 
        non_assembly_actions = ['other', 'NA']
    if all(action in non_assembly_actions for action in following_actions):
        completed = True
    return completed
      
# find next action based on the following actions
def find_next_action(following_actions, category):
    next_action = None
    completed = is_complete(following_actions, category)
    if completed:
        return completed, next_action
    else:
        # find the next action that is not other or NA
        for action in following_actions:
            if action not in ['other', 'NA']:
                next_action = action
                break
        assert next_action is not None, f"No next action found in following actions: {following_actions}"
        return completed, next_action

# read the annotation for the video and return a dict, where is the key is the action and the value is the number of the action
def read_action_annotation(annotations):
    action_dict = {}
    for annotation in annotations:
        label = annotation['label']
        if label not in action_dict:
            action_dict[label] = 0
        action_dict[label] += 1
    return action_dict      


# create adj matrix based on the connection_dict
def get_adj_matrix(category, category_connection_dict, category_part_id_dict):
    if category not in category_connection_dict.keys() or category not in category_part_id_dict.keys():
        raise ValueError(f"Category {category} not found in connection dictionary.")
    adj_matrix = np.zeros((len(category_part_id_dict[category]), len(category_part_id_dict[category])), dtype=int)
    for part1, part2 in category_connection_dict[category]:
        adj_matrix[part1 - 1][part2 - 1] = 1
        adj_matrix[part2 - 1][part1 - 1] = 1  
    return adj_matrix

# check if two parts are connected after installation
def is_connected(part1, part2, category, category_adj_matrix_dict):
    if category not in category_adj_matrix_dict:
        raise ValueError(f"Category {category} not found in adj matrix.")
    adj_matrix = category_adj_matrix_dict[category]
    is_connected = adj_matrix[part1 - 1][part2 - 1] == 1
    return is_connected

# find all parts that are connected to a given part
def find_connected_parts(part_id, category, category_adj_matrix_dict):
    if category not in category_adj_matrix_dict:
        raise ValueError(f"Category {category} not found in adj matrix.")
    
    adj_matrix = category_adj_matrix_dict[category]
    connected_parts = []
    
    for i in range(adj_matrix.shape[0]):
        if adj_matrix[part_id - 1][i] == 1:
            connected_parts.append(i + 1)  # Convert to 1-based index
    
    return connected_parts

# create non-repeated four pairs of the parts based on the adj matrix, they can be either connected or not connected. 
# return two lists, one for the connected pairs and the other for the non-connected pairs
def random_pick_pairs(category, category_adj_matrix_dict, num=4):
    category =  category.replace(' ', '_')
    if category not in category_adj_matrix_dict:
        raise ValueError(f"Category {category} not found in adj matrix.")
    
    adj_matrix = category_adj_matrix_dict[category]
    num_parts = adj_matrix.shape[0]
    
    connected_pairs = []
    non_connected_pairs = []
    
    part_indices = list(range(num_parts))
    random.shuffle(part_indices)  # Shuffle to ensure randomness
    cnt = 0
    for i in range(num_parts):
        for j in range(i + 1, num_parts):
            part1, part2 = part_indices[i], part_indices[j]
            cnt += 1
            if is_connected(part1 + 1, part2 + 1, category, category_adj_matrix_dict):
                connected_pairs.append((part1 + 1, part2 + 1))
            else:
                non_connected_pairs.append((part1 + 1, part2 + 1))
            if cnt == num:
                break
        if cnt == num:
            break    
    return connected_pairs, non_connected_pairs

# classify the action
def is_assembly_action(action):
    if action is None:
        return False
    assembly_keywords = ['attach', 'insert', 'tighten', 'spin', 'slide']
    if any(keyword in action.lower() for keyword in assembly_keywords):
        return True
    return False

def is_preparation_action(action):
    if action is None:
        return False
    preparation_keywords = ['pick up', 'lay down', 'flip', 'align', 'rotate', 'push', 'position']
    if any(keyword in action.lower() for keyword in preparation_keywords):
        return True
    return False

# determine if the action is manipualting a part
def is_manipulating_part(action, part_name):
    if action is None:
        return False
    part_name = part_name.lower()
    if part_name in action.lower():
        return True
    return False

def get_manipulated_part(action, general_category, part_type_dict):
    """
    Returns the part name being manipulated in the action_label, or None if not found.
    """
    if action is None:
        return None
    part_names = part_type_dict[general_category.replace(" ", "_")]
    action_label_lower = action.lower()
    for part in part_names:
        if part.lower() in action_label_lower:
            return part
    return None

# create the question option from the action dict and return a question dict
def create_act_question_dict(specific_action_set_dict, category, action=None):
    # randomly pick three non-target actions from the list of actions
    non_target_actions = specific_action_set_dict[category].copy()
    
    if action is not None: 
        assert action in specific_action_set_dict[category], f"Action {action} not found in specific action set for category {category}"
        non_target_actions.remove(action)
        random.shuffle(non_target_actions)
        non_target_actions = non_target_actions[:2]
        action_selections = non_target_actions + [action]
    else:
        action_selections = random.sample(non_target_actions, 3)
    random.shuffle(action_selections)
    question_list = action_selections + ['no action required']
    return question_list