import os
import matplotlib as mpl

# official
from openai import OpenAI
client = OpenAI(api_key="xxx", base_url="xxx")
import time

# mpl.use('Agg')
mpl.use('TkAgg')
import matplotlib.pyplot as plt
# plt.style.use('default')
plt.style.use('Solarize_Light2')
import pandas as pd
import numpy as np
from sklearn import preprocessing
import copy
import time
clip_num = 10
overlap = 20
time_steps = 20


def extract_cycle(left_foot, right_foot):
	init_contact_f = terminal_stance_f = terminal_swing_f = -1
	foot_diff = left_foot - right_foot
	foot_diff = foot_diff.tolist()
	i = 0
	first_zero_ind = second_zero_ind = -1
	# print(foot_diff)
	cnt = 0
	cycle_arr = []
	pre_zero_ind = -1
	while i < len(foot_diff) - 1:
		if (foot_diff[i] < 0 and foot_diff[i + 1] > 0) or (foot_diff[i] > 0 and foot_diff[i + 1] < 0):
			if first_zero_ind == -1:
				first_zero_ind = i
			elif second_zero_ind == -1:
				second_zero_ind = i
			else:
				pre_zero_ind = first_zero_ind
				first_zero_ind = second_zero_ind
				second_zero_ind = i
				# print(first_zero_ind, second_zero_ind)
			if first_zero_ind != -1 and second_zero_ind != -1:
				min_foot_dis = min(foot_diff[first_zero_ind:second_zero_ind])
				max_foot_dis = max(foot_diff[first_zero_ind:second_zero_ind])
				max_foot_dis = max(abs(min_foot_dis), abs(max_foot_dis))
				try:
					max_ind = foot_diff.index(max_foot_dis, first_zero_ind, second_zero_ind)
				except:
					max_ind = foot_diff.index(-max_foot_dis, first_zero_ind, second_zero_ind)
				# print(max_ind)
				if init_contact_f == -1:
					init_contact_f = max_ind
				elif terminal_stance_f == -1:
					terminal_stance_f = max_ind
				elif terminal_swing_f == -1:
					terminal_swing_f = max_ind
					# print(init_contact_f, terminal_stance_f, terminal_swing_f)
					cycle_arr.append([init_contact_f, pre_zero_ind, terminal_stance_f, first_zero_ind, terminal_swing_f])
				else:
					init_contact_f = terminal_swing_f
					terminal_stance_f = max_ind
					terminal_swing_f = -1
		i += 1
	return cycle_arr


def process_dataset_KS20_cycle_turns(save_dir, fr=10):
	global overlap, time_steps, client
	try:
		os.mkdir('Datasets/KS20/')
	except:
		pass
	save_dir = 'Datasets/KS20/' + save_dir
	try:
		os.mkdir(save_dir)
	except:
		pass
	overlap = fr
	time_steps = fr
	a = 'KS20/'
	label = []
	X = []
	Y = []
	Z = []
	label_gallery = []
	X_gallery = []
	Y_gallery = []
	Z_gallery = []
	label_probe = []
	X_probe = []
	Y_probe = []
	Z_probe = []
	views = ['frontal', 'left_diagonal', 'left_lateral', 'right_diagonal', 'right_lateral']
	settings = ['gc1', 'gc2', 'gc3']
	gallery_views = []
	probe_views = []
	skeleton_num = 0
	turns_cnt = 0
	for i in range(20):
		gallery_num, probe_num = turns_cnt % 3, (turns_cnt + 1) % 3
		gallery_views.append(settings[gallery_num])
		probe_views.append(settings[probe_num])
		turns_cnt += 1
	for view_ind, view in enumerate(views):
		p_dir = os.listdir(a + view)
		current_num = -1
		p_dir = sorted(p_dir)
		for p in p_dir:
			p_num = int(p.split('_')[1].split('body')[1])
			if 1 <= p_num <= 4:
				p_num -= 1
			elif 7 <= p_num <= 9:
				p_num -= 3
			elif 11 <= p_num <= 17:
				p_num -= 4
			elif 19 <= p_num <= 24:
				p_num -= 5
			print('Process ID: %d | Gallery Seq: %s | Probe Seq: %s | Train Seq: Others' % (p_num, gallery_views[current_num], probe_views[current_num]))
			current_setting = p.split('_')[0]
			if current_num != p_num:
				# print(current_num, p_num, current_setting)
				if current_num != -1:
					if current_setting == gallery_views[current_num]:
						# print('gallery', current_setting)
						X_gallery.append(x)
						Y_gallery.append(y)
						Z_gallery.append(z)
						label_gallery.append(current_num)
					elif current_setting == probe_views[current_num]:
						# print('probe', current_setting)
						X_probe.append(x)
						Y_probe.append(y)
						Z_probe.append(z)
						label_probe.append(current_num)
					else:
						X.append(x)
						Y.append(y)
						Z.append(z)
						label.append(current_num)
				current_num = p_num
				x = []
				y = []
				z = []
			timestamp = int(p.split('_')[2])
			with open(a + view + '/' + p, 'r') as f:
				skeleton_num += 1
				lines = f.readlines()
				cnt = 0
				x_t = []
				y_t = []
				z_t = []
				for i in range(25):
					coor_x, coor_y, coor_z = \
						float(lines[i].split(',')[1]), float(lines[i].split(',')[2]), float(lines[i].split(',')[3])
					x_t.append(coor_x)
					y_t.append(coor_y)
					z_t.append(coor_z)
				cnt += 1
			x.append(x_t)
			y.append(y_t)
			z.append(z_t)
	def get_npy_data(save_dir, X, Y ,Z, label, type):
		print('Process %s data' % type)
		x_source = []
		y_source = []
		z_source = []
		frames_cnt = 0
		ids = {}
		frame_id = []
		seq_ids = []
		for s in range(0, time_steps):
			for index, xx_row in enumerate(X):
				x_row = copy.deepcopy(xx_row[s:])
				if type=='Train':
					t = [x_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(x_row) - overlap) // (overlap // 2) + 1)]
				elif s==0:
					t = [x_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(x_row) // overlap)]
				else:
					continue
				person = label[index]
				if person not in ids.keys():
					ids[person] = []
				if len(t) > 0:
					ids[person].extend([i + frames_cnt for i in range(len(t))])
					seq_ids.extend([index for i in range(len(t))])
				frame_id.extend([person for i in range(len(t))])
				frames_cnt += len(t)
				if len(t) > 0:
					t = sum(t, [])
					x_source.extend(t)
			for index, yy_row in enumerate(Y):
				y_row = yy_row[s:]
				if type == 'Train':
					t = [y_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(y_row) - overlap) // (overlap // 2) + 1)]
				elif s==0:
					t = [y_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(y_row) // overlap)]
				else:
					continue
				if len(t) > 0:
					t = sum(t, [])
					y_source.extend(t)
			for index, zz_row in enumerate(Z):
				z_row = zz_row[s:]
				if type == 'Train':
					t = [z_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(z_row) - overlap) // (overlap // 2) + 1)]
				elif s==0:
					t = [z_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(z_row) // overlap)]
				else:
					continue
				if len(t) > 0:
					t = sum(t, [])
					z_source.extend(t)
		x_source = np.array(x_source)
		y_source = np.array(y_source)
		z_source = np.array(z_source)
		if type == 'Train':
			save_dir += 'train_npy_data/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			np.save(save_dir + 'source_x_KS20_' + str(fr) + '.npy', x_source)
			np.save(save_dir + 'source_y_KS20_' + str(fr) + '.npy', y_source)
			np.save(save_dir + 'source_z_KS20_' + str(fr) + '.npy', z_source)
			np.save(save_dir + 'ids_KS20_' + str(fr) + '.npy', ids)
			np.save(save_dir + 'frame_id_KS20_' + str(fr) + '.npy', frame_id)
			np.save(save_dir + 'seq_id_KS20_' + str(fr) + '.npy', seq_ids)
			print(x_source.shape, y_source.shape, z_source.shape, len(ids), len(frame_id), len(seq_ids))
		else:
			save_dir += 'test_npy_data/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			save_dir += type + '/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			np.save(save_dir + 't_source_x_KS20_' + str(fr) + '.npy', x_source)
			np.save(save_dir + 't_source_y_KS20_' + str(fr) + '.npy', y_source)
			np.save(save_dir + 't_source_z_KS20_' + str(fr) + '.npy', z_source)
			np.save(save_dir + 'ids_KS20_' + str(fr) + '.npy', ids)
			np.save(save_dir + 'frame_id_KS20_' + str(fr) + '.npy', frame_id)
			np.save(save_dir + 'seq_id_KS20_' + str(fr) + '.npy', seq_ids)
			print(x_source.shape, y_source.shape, z_source.shape, len(ids), len(frame_id), len(seq_ids))

	get_npy_data(save_dir, X, Y, Z, label, type='Train')
	get_npy_data(save_dir, X_gallery, Y_gallery, Z_gallery, label_gallery, type='gallery')
	get_npy_data(save_dir, X_probe, Y_probe, Z_probe, label_probe, type='probe')



	if type == "deepseek-ai/DeepSeek-V3":
		name = 'DeepSeek-V3'
	elif type == "deepseek-ai/DeepSeek-R1":
		name = 'DeepSeek-R1'
	elif type == 'Qwen/Qwen3-32B':
		name = 'Qwen3-32B'
	elif type == 'Qwen/Qwen3-235B-A22B':
		name = 'Qwen3-235B'
	elif type == 'gpt-4.1':
		client = OpenAI(api_key="xxx")
		name = type
	elif type == 'Gemini-2.5-pro':
		name = 'gemini-2.5-pro-preview-03-25'
		from google import genai

		client = genai.Client(api_key="xxx")

	if question_num == 1:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
		        "I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
		        "'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
		        "'RightAnkle 18', 'RightFoot 19', 'SpineShoulder 20', 'LeftHandTip 21', 'LeftThumb 22', 'RightHandTip 23', 'RightThumb 24' " \
		        "\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please shortly summarize the key gait attributes based on these positions." \
				" \n\n"
	elif question_num == 2:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
		        "I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
		        "'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
		        "'RightAnkle 18', 'RightFoot 19', 'SpineShoulder 20', 'LeftHandTip 21', 'LeftThumb 22', 'RightHandTip 23', 'RightThumb 24' " \
		        "\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
		        "describe shortly how each body part (i.e., ‘head’, ‘hands’, ‘torso’, and ‘legs’)  moves in this gait cycle." \
				" \n\n"
	elif question_num == 22:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
		        "I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
		        "'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
		        "'RightAnkle 18', 'RightFoot 19', 'SpineShoulder 20', 'LeftHandTip 21', 'LeftThumb 22', 'RightHandTip 23', 'RightThumb 24' " \
		        "\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
		        "describe shortly how each body part (i.e., ‘head’, ‘left hand’, 'right hand', ‘torso’, ‘left leg’, and 'right leg')  moves in this gait cycle." \
				" \n\n"
	elif question_num == 3:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19', 'SpineShoulder 20', 'LeftHandTip 21', 'LeftThumb 22', 'RightHandTip 23', 'RightThumb 24' " \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"separate the gait into three phases (i.e., start, middle, end), and describe shortly how a person does such gait." \
				" \n\n"
	elif question_num == 33:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19', 'SpineShoulder 20', 'LeftHandTip 21', 'LeftThumb 22', 'RightHandTip 23', 'RightThumb 24' " \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"separate the gait into three phases (i.e., start, stance phase, swing phase, end), and describe shortly how a person does such gait." \
				" \n\n"


	person_gait_sets_prompt = {}
	person_gait_sets_answer = {}
	person_gait_sets_reasoning = {}
	person_gait_sets_prompt_list = []
	person_gait_sets_answer_list = []
	person_gait_sets_reasoning_list = []

	total_num = len(X)
	for index, xx_row in enumerate(X):
		print('%d / %d, Label: %d' % (index, total_num, label[index]))
		if label[index] not in person_gait_sets_prompt.keys():
			person_gait_sets_prompt[label[index]] = []
			person_gait_sets_answer[label[index]] = []
			person_gait_sets_reasoning[label[index]] = []
		pos_str = query
		pos_str += 'X positions (Shape: %s):\n' % str(np.array(xx_row).shape)
		pos_str += '\n' + str(xx_row) + '\n\n'
		pos_str += 'Y positions (Shape: %s):\n' % str(np.array(xx_row).shape)
		pos_str += '\n' + str(Y[index]) + '\n\n'
		pos_str += 'Z positions (Shape: %s):\n' % str(np.array(xx_row).shape)
		pos_str += '\n' + str(Z[index]) + "\n\n Please respond with strictly less than 250 characters (including spaces), and keep the important numbers/values/text as much as possible " \
			"(e.g., remove '#', '*', '-', and other meaningless symbols)."

		person_gait_sets_prompt[label[index]].append(pos_str)
		person_gait_sets_prompt_list.append(pos_str)

		if type != 'Gemini-2.5-pro':
			messages = [{"role": "user", "content": pos_str}]
			solved_flag = False
			while True:
				if solved_flag == True:
					break
				try:
					response = client.chat.completions.create(
						model=type,
						messages=messages
					)
					if type == "deepseek-ai/DeepSeek-R1":
						reasoning_content = response.choices[0].message.reasoning_content
						person_gait_sets_reasoning[label[index]].append(reasoning_content)
						person_gait_sets_reasoning_list.append(reasoning_content)
					content = response.choices[0].message.content
					solved_flag = True
				except Exception as e:
					print(e)
					time.sleep(10)
		elif type == 'Gemini-2.5-pro':
			solved_flag = False
			while True:
				if solved_flag == True:
					break
				try:
					response = client.models.generate_content(
						model=name, contents=pos_str
					)
					content = response.text
					solved_flag = True
				except Exception as e:
					time.sleep(10)

		person_gait_sets_answer[label[index]].append(content)
		person_gait_sets_answer_list.append(content)

		print(content)

	try:
		os.mkdir('./ques_' + str(question_num))
	except:
		pass
	np.save('ques_' + str(question_num) + '/KS20_prompt_dict_' + name + '.npy', person_gait_sets_prompt)
	np.save('ques_' + str(question_num) + '/KS20_answer_dict_' + name + '.npy', person_gait_sets_answer)

	np.save('ques_' + str(question_num) + '/KS20_prompt_list_' + name + '.npy', person_gait_sets_prompt_list)
	np.save('ques_' + str(question_num) + '/KS20_answer_list_' + name + '.npy', person_gait_sets_answer_list)

	# if type == 'deepseek-reasoner':
	if type == "deepseek-ai/DeepSeek-R1":
		np.save('ques_' + str(question_num) + '/KS20_reasoning_dict_' + name + '.npy', person_gait_sets_reasoning)
		np.save('ques_' + str(question_num) + '/KS20_reasoning_list_' + name + '.npy',
				person_gait_sets_reasoning_list)



def process_dataset_KGBD_cycle_turns(save_dir, fr=6):
	global overlap, time_steps, dataset, type, question_num, client
	try:
		os.mkdir('Datasets/KGBD/')
	except:
		pass
	save_dir = 'Datasets/KGBD/' + save_dir
	try:
		os.mkdir(save_dir)
	except:
		pass
	overlap = fr
	time_steps = fr
	a = 'KGBD/kinect gait raw dataset/'
	p_dir = os.listdir(a)
	label = []
	X = []
	Y = []
	Z = []
	gal_label = []
	gal_X = []
	gal_Y = []
	gal_Z = []
	pro_label = []
	pro_X = []
	pro_Y = []
	pro_Z = []
	turns_cnt = 0
	p_dir = sorted(p_dir)
	train_video_num = 0
	for p in p_dir:
		if 'Person' not in p:
			continue
		# print(p)
		p_num = int(p.split('Person')[1])
		data_dir = a + p
		fold_dir = os.listdir(data_dir)
		fold_dir = sorted(fold_dir)
		if p_num == 15:
			rand_seq_nums = [turns_cnt % len(fold_dir), (turns_cnt + 1) % len(fold_dir)]
			gal_seq_num = [rand_seq_nums[0]]
			pro_seq_num = [rand_seq_nums[1]]
			print('Person ID: %d | Gallery Seqs: %s | Probe Seq: %s | Total Seq: %d' % (
			p_num, str(gal_seq_num), str(pro_seq_num), len(fold_dir)))
		else:
			if len(fold_dir) == 4:
				rand_seq_nums = [turns_cnt % len(fold_dir), (turns_cnt + 1) % len(fold_dir)]
				gal_seq_num = [rand_seq_nums[0]]
				pro_seq_num = [rand_seq_nums[1]]
			elif len(fold_dir) == 5:
				rand_seq_nums = [turns_cnt % len(fold_dir), (turns_cnt + 1) % len(fold_dir), (turns_cnt + 2) % len(fold_dir)]
				gal_seq_num = rand_seq_nums[:2]
				pro_seq_num = [rand_seq_nums[2]]
			elif len(fold_dir) == 6:
				rand_seq_nums = [turns_cnt % len(fold_dir), (turns_cnt + 1) % len(fold_dir), (turns_cnt + 2) % len(fold_dir), (turns_cnt + 3) % len(fold_dir)]
				gal_seq_num = rand_seq_nums[:2]
				pro_seq_num = rand_seq_nums[2:4]
			print('Person ID: %d | Gallery Seqs: %s | Probe Seq: %s | Total Seq: %d' % (p_num, str(gal_seq_num), str(pro_seq_num), len(fold_dir)))
		turns_cnt += 1
		train_video_num += len(fold_dir) - len(gal_seq_num) - len(pro_seq_num)
		for seq_num, txt_ind in enumerate(fold_dir):
			with open(a + p + '/' + txt_ind, 'r') as f:
				lines = f.readlines()
				x = []
				y = []
				z = []
				x_t = []
				y_t = []
				z_t = []
				cnt = 0
				for line in lines:
					coors = line.split(';')[1:]
					x_t.append(float(coors[0]))
					y_t.append(float(coors[1]))
					z_t.append(float(coors[2]))
					cnt += 1
					if cnt % 20 == 0:
						x.append(x_t)
						y.append(y_t)
						z.append(z_t)
						x_t = []
						y_t = []
						z_t = []
			if seq_num not in rand_seq_nums:
				X.append(x[clip_num:-clip_num])
				Y.append(y[clip_num:-clip_num])
				Z.append(z[clip_num:-clip_num])
				label.append(p_num)
			elif seq_num in gal_seq_num:
				gal_X.append(x[clip_num:-clip_num])
				gal_Y.append(y[clip_num:-clip_num])
				gal_Z.append(z[clip_num:-clip_num])
				gal_label.append(p_num)
			elif seq_num in pro_seq_num:
				pro_X.append(x[clip_num:-clip_num])
				pro_Y.append(y[clip_num:-clip_num])
				pro_Z.append(z[clip_num:-clip_num])
				pro_label.append(p_num)

	def get_npy_data(save_dir, X, Y ,Z, label, type):
		x_source = []
		y_source = []
		z_source = []
		frames_cnt = 0
		ids = {}
		frame_id = []
		seq_ids = []
		big_cycles = []
		small_cycles = []
		video_ids = []
		for s in range(0, 1):
			for index, xx_row in enumerate(X):
				# extract gait cycle
				individual_seqs = copy.deepcopy(xx_row[s:])
				individual_seqs = np.array(individual_seqs)
				end_num = individual_seqs.shape[0]
				cycle_arr = extract_cycle(left_foot=individual_seqs[:, -2], right_foot=individual_seqs[:, -1])

				cycle_points = []

				# extact two cycles in the fist and last half intervals
				for ind, cycle in enumerate(cycle_arr):
					if (cycle[0] <= individual_seqs.shape[0] // 2 < cycle[-1]):
						if cycle[-1] - cycle[0] > 100:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
								 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						elif cycle[-1] - cycle[0] < 10:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
									cycle_arr[ind + try_cnt][0] < 10:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
								small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
								 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						else:
							cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
					elif cycle[0] >= individual_seqs.shape[0] // 2:
						if cycle[-1] - cycle[0] > 100:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0], cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						elif cycle[-1] - cycle[0] < 10:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
									cycle_arr[ind + try_cnt][0] < 10:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
								small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
								 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						else:
							cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
						break


				x_row = copy.deepcopy(xx_row[cycle_arr[0][0]:cycle_arr[-1][-1]])


				if type=='XX':
					t = [x_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(x_row) - overlap) // (overlap // 2) + 1)]
				else:
					t = [x_row[(i * overlap): (i * overlap + overlap)] for i in range(len(x_row) // overlap)]
				person = label[index]
				if person not in ids.keys():
					ids[person] = []
				if len(t) > 0:
					ids[person].extend([i + frames_cnt for i in range(len(t))])
					for i in range(len(t)):
						if 0 <= i < len(t) // 2:
							seq_ids.append(2 * index)
						elif len(t) // 2 <= i:
							seq_ids.append(2 * index + 1)
					video_ids.append(label[index])
					video_ids.append(label[index])
				frame_id.extend([person for i in range(len(t))])
				frames_cnt += len(t)
				if len(t) > 0:
					t = sum(t, [])
					x_source.extend(t)
				y_row = copy.deepcopy(Y[index][s:][cycle_arr[0][0]:cycle_arr[-1][-1]])
				if type == 'XX':
					t = [y_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(y_row) - overlap) // (overlap // 2) + 1)]
				else:
					t = [y_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(y_row) // overlap)]
				if len(t) > 0:
					t = sum(t, [])
					y_source.extend(t)
				z_row = copy.deepcopy(Z[index][s:][cycle_arr[0][0]:cycle_arr[-1][-1]])
				if type == 'XX':
					t = [z_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(z_row) - overlap) // (overlap // 2) + 1)]
				else:
					t = [z_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(z_row) // overlap)]
				if len(t) > 0:
					t = sum(t, [])
					z_source.extend(t)
		x_source = np.array(x_source)
		y_source = np.array(y_source)
		z_source = np.array(z_source)
		assert len(x) == len(y) and len(y) == len(z)
		if type == 'Train':
			save_dir += 'train_npy_data/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			np.save(save_dir + 'source_x_KGBD_' + str(fr) + '.npy', x_source)
			np.save(save_dir + 'source_y_KGBD_' + str(fr) + '.npy', y_source)
			np.save(save_dir + 'source_z_KGBD_' + str(fr) + '.npy', z_source)
			np.save(save_dir + 'ids_KGBD_' + str(fr) + '.npy', ids)
			np.save(save_dir + 'frame_id_KGBD_' + str(fr) + '.npy', frame_id)
			np.save(save_dir + 'seq_id_KGBD_' + str(fr) + '.npy', seq_ids)
			np.save(save_dir + 'seq_id_class_KGBD_' + str(fr) + '.npy', video_ids)
		else:
			save_dir += 'test_npy_data/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			save_dir += type + '/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			np.save(save_dir + 't_source_x_KGBD_' + str(fr) + '.npy', x_source)
			np.save(save_dir + 't_source_y_KGBD_' + str(fr) + '.npy', y_source)
			np.save(save_dir + 't_source_z_KGBD_' + str(fr) + '.npy', z_source)
			np.save(save_dir + 'ids_KGBD_' + str(fr) + '.npy', ids)
			np.save(save_dir + 'frame_id_KGBD_' + str(fr) + '.npy', frame_id)
			np.save(save_dir + 'seq_id_KGBD_' + str(fr) + '.npy', seq_ids)
		print(x_source.shape, y_source.shape, z_source.shape, len(ids), len(frame_id), len(seq_ids), len(video_ids), train_video_num)
		print(len(big_cycles), big_cycles)
		print(len(small_cycles), small_cycles)


	get_npy_data(save_dir, X, Y, Z, label, type='Train')
	get_npy_data(save_dir, gal_X, gal_Y, gal_Z, gal_label, type='gallery')
	get_npy_data(save_dir, pro_X, pro_Y, pro_Z, pro_label, type='probe')

	exit()



	if type == "deepseek-ai/DeepSeek-V3":
		name = 'DeepSeek-V3'
	elif type == "deepseek-ai/DeepSeek-R1":
		name = 'DeepSeek-R1'
	elif type == 'Qwen/Qwen3-32B':
		name = 'Qwen3-32B'
	elif type == 'Qwen/Qwen3-235B-A22B':
		name = 'Qwen3-235B'
	elif type == 'gpt-4.1':
		client = OpenAI(api_key="xxx")
		name = type
	elif type == 'Gemini-2.5-pro':
		name = 'gemini-2.5-pro-preview-03-25'
		from google import genai

		client = genai.Client(api_key="xxx")

	if question_num == 1:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please shortly summarize the key gait attributes based on these positions." \
				" \n\n"
	elif question_num == 2:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"describe shortly how each body part (i.e., ‘head’, ‘hands’, ‘torso’, and ‘legs’)  moves in this gait cycle." \
				" \n\n"
	elif question_num == 22:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"describe shortly how each body part (i.e., ‘head’, ‘left hand’, 'right hand', ‘torso’, ‘left leg’, and 'right leg')  moves in this gait cycle." \
				" \n\n"
	elif question_num == 3:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"separate the gait into three phases (i.e., start, middle, end), and describe shortly how a person does such gait." \
				" \n\n"
	elif question_num == 33:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"separate the gait into four phases (i.e., start, stance phase, swing phase, end), and describe shortly how a person does such gait." \
				" \n\n"

	person_gait_sets_prompt = {}
	person_gait_sets_answer = {}
	person_gait_sets_reasoning = {}
	person_gait_sets_prompt_list = []
	person_gait_sets_answer_list = []
	person_gait_sets_reasoning_list = []

	total_num = len(X)
	for index, xx_row in enumerate(X):
		print('%d / %d, Label: %d' % (index, total_num, label[index]))
		if label[index] not in person_gait_sets_prompt.keys():
			person_gait_sets_prompt[label[index]] = []
			person_gait_sets_answer[label[index]] = []
			person_gait_sets_reasoning[label[index]] = []

		# extract gait cycle
		individual_seqs = copy.deepcopy(xx_row)
		individual_seqs = np.array(individual_seqs)
		end_num = individual_seqs.shape[0]
		cycle_arr = extract_cycle(left_foot=individual_seqs[:, -2], right_foot=individual_seqs[:, -1])

		if len(cycle_arr) == 0:
			continue

		cycle_points = []
		# extact three cycles in front, middle, back intervals
		for ind, cycle in enumerate(cycle_arr):
			if (cycle[0] <= individual_seqs.shape[0] // 2 < cycle[-1]):
				if cycle[-1] - cycle[0] > 100:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][
						0] > 100:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
						big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
						 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				elif cycle[-1] - cycle[0] < 10:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
							cycle_arr[ind + try_cnt][0] < 10:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
						small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
						 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				else:
					cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
			elif cycle[0] >= individual_seqs.shape[0] // 2:
				if cycle[-1] - cycle[0] > 100:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][
						0] > 100:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
						big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0], cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				elif cycle[-1] - cycle[0] < 10:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
							cycle_arr[ind + try_cnt][0] < 10:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
						small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
						 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				else:
					cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
				break


		x_row = copy.deepcopy(xx_row[cycle_arr[0][0]:cycle_arr[-1][-1]])
		y_row = copy.deepcopy(Y[index][cycle_arr[0][0]:cycle_arr[-1][-1]])
		z_row = copy.deepcopy(Z[index][cycle_arr[0][0]:cycle_arr[-1][-1]])

		for cycle_index, cycle_interval in enumerate(cycle_points):

			pos_str = query
			cycle_seq = x_row[cycle_interval[0]:cycle_interval[1]]

			pos_str += 'X positions (Shape: %s):\n' % str(np.array(cycle_seq).shape)
			pos_str += '\n' + str(cycle_seq) + '\n\n'
			pos_str += 'Y positions (Shape: %s):\n' % str(np.array(cycle_seq).shape)
			pos_str += '\n' + str(y_row[cycle_interval[0]:cycle_interval[1]]) + '\n\n'
			pos_str += 'Z positions (Shape: %s):\n' % str(np.array(cycle_seq).shape)
			pos_str += '\n' + str(z_row[cycle_interval[0]:cycle_interval[1]]) + "\n\n Please respond with strictly less than 250 characters (including spaces), and keep the important numbers/values/text as much as possible " \
												"(e.g., remove '#', '*', '-', and other meaningless symbols)."

			person_gait_sets_prompt[label[index]].append(pos_str)
			person_gait_sets_prompt_list.append(pos_str)

			print(str(np.array(cycle_seq).shape))

			if type != 'Gemini-2.5-pro':
				messages = [{"role": "user", "content": pos_str}]
				# type = 'deepseek-reasoner'
				solved_flag = False
				while True:
					if solved_flag == True:
						break
					try:
						response = client.chat.completions.create(
							# model="deepseek-reasoner",
							model=type,
							messages=messages
						)
						# if type == 'deepseek-reasoner':
						if type == "deepseek-ai/DeepSeek-R1":
							reasoning_content = response.choices[0].message.reasoning_content
							person_gait_sets_reasoning[label[index]].append(reasoning_content)
							person_gait_sets_reasoning_list.append(reasoning_content)
						content = response.choices[0].message.content
						solved_flag = True
					except Exception as e:
						# print(e)
						# print('sleep and wait')
						time.sleep(10)
			elif type == 'Gemini-2.5-pro':
				solved_flag = False
				while True:
					if solved_flag == True:
						break
					try:
						response = client.models.generate_content(
							model=name, contents=pos_str
						)
						# print(response.text)
						content = response.text
						solved_flag = True
					except Exception as e:
						# print(e)
						# print('sleep and wait')
						time.sleep(10)

			person_gait_sets_answer[label[index]].append(content)
			person_gait_sets_answer_list.append(content)

			print(content)

		if index % 50 == 0:
			try:
				os.mkdir('./ques_' + str(question_num))
			except:
				pass
			np.save('ques_' + str(question_num) + '/KGBD_prompt_dict_' + name + '.npy', person_gait_sets_prompt)
			np.save('ques_' + str(question_num) + '/KGBD_answer_dict_' + name + '.npy', person_gait_sets_answer)

			np.save('ques_' + str(question_num) + '/KGBD_prompt_list_' + name + '.npy', person_gait_sets_prompt_list)
			np.save('ques_' + str(question_num) + '/KGBD_answer_list_' + name + '.npy', person_gait_sets_answer_list)

			# if type == 'deepseek-reasoner':
			if type == "deepseek-ai/DeepSeek-R1":
				np.save('ques_' + str(question_num) + '/KGBD_reasoning_dict_' + name + '.npy', person_gait_sets_reasoning)
				np.save('ques_' + str(question_num) + '/KGBD_reasoning_list_' + name + '.npy', person_gait_sets_reasoning_list)


	try:
		os.mkdir('./ques_' + str(question_num))
	except:
		pass
	np.save('ques_' + str(question_num) + '/KGBD_prompt_dict_' + name + '.npy', person_gait_sets_prompt)
	np.save('ques_' + str(question_num) + '/KGBD_answer_dict_' + name + '.npy', person_gait_sets_answer)

	np.save('ques_' + str(question_num) + '/KGBD_prompt_list_' + name + '.npy', person_gait_sets_prompt_list)
	np.save('ques_' + str(question_num) + '/KGBD_answer_list_' + name + '.npy', person_gait_sets_answer_list)

	# if type == 'deepseek-reasoner':
	if type == "deepseek-ai/DeepSeek-R1":
		np.save('ques_' + str(question_num) + '/KGBD_reasoning_dict_' + name + '.npy', person_gait_sets_reasoning)
		np.save('ques_' + str(question_num) + '/KGBD_reasoning_list_' + name + '.npy',
				person_gait_sets_reasoning_list)




def process_dataset_IAS_cycle_turns(save_dir, fr=6):
	global overlap, time_steps, client
	preprocess_IAS('Train')
	preprocess_IAS('A')
	preprocess_IAS('B')
	try:
		os.mkdir('Datasets/IAS/')
	except:
		pass
	save_dir = 'Datasets/IAS/' + save_dir
	try:
		os.mkdir(save_dir)
	except:
		pass
	global overlap, time_steps
	overlap = fr
	time_steps = fr
	X = np.load('./IAS/Training_x.npy', allow_pickle=True).tolist()
	Y = np.load('./IAS/Training_y.npy', allow_pickle=True).tolist()
	Z = np.load('./IAS/Training_z.npy', allow_pickle=True).tolist()
	label = np.load('./IAS/Training_label.npy', allow_pickle=True).tolist()


	A_X = np.load('./IAS/TestingA_x.npy', allow_pickle=True).tolist()
	A_Y = np.load('./IAS/TestingA_y.npy', allow_pickle=True).tolist()
	A_Z = np.load('./IAS/TestingA_z.npy', allow_pickle=True).tolist()
	A_label = np.load('./IAS/TestingA_label.npy', allow_pickle=True).tolist()

	B_X = np.load('./IAS/TestingB_x.npy', allow_pickle=True).tolist()
	B_Y = np.load('./IAS/TestingB_y.npy', allow_pickle=True).tolist()
	B_Z = np.load('./IAS/TestingB_z.npy', allow_pickle=True).tolist()
	B_label = np.load('./IAS/TestingB_label.npy', allow_pickle=True).tolist()

	def get_npy_data(save_dir, X, Y ,Z, label, type):
		print('Process %s data' % type)
		x_source = []
		y_source = []
		z_source = []
		frames_cnt = 0
		ids = {}
		frame_id = []
		seq_ids = []
		big_cycles = []
		small_cycles = []
		for s in range(0, time_steps):
			for index, zz_row in enumerate(Z):

				# extract gait cycle
				individual_seqs = copy.deepcopy(zz_row[s:])
				individual_seqs = np.array(individual_seqs)
				end_num = individual_seqs.shape[0]
				cycle_arr = extract_cycle(left_foot=individual_seqs[:, 15], right_foot=individual_seqs[:, 19])

				cycle_points = []

				# extact two cycles in the fist and last half intervals
				for ind, cycle in enumerate(cycle_arr):
					if (cycle[0] <= individual_seqs.shape[0] // 2 < cycle[-1]):
						if cycle[-1] - cycle[0] > 100:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
								 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						elif cycle[-1] - cycle[0] < 10:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
									cycle_arr[ind + try_cnt][0] < 10:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
								small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
								 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						else:
							cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
					elif cycle[0] >= individual_seqs.shape[0] // 2:
						if cycle[-1] - cycle[0] > 100:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0], cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						elif cycle[-1] - cycle[0] < 10:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
									cycle_arr[ind + try_cnt][0] < 10:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
								small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
								 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						else:
							cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
						break


				z_row = copy.deepcopy(zz_row[s:][cycle_arr[0][0]:cycle_arr[-1][-1]])

				if type == 'Train':
					t = [z_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(z_row) - overlap) // (overlap // 2) + 1)]
				elif s == 0:
					t = [z_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(z_row) // overlap)]
				else:
					continue

				if len(t) > 0:
					t = sum(t, [])
					z_source.extend(t)
					for i in range(len(t)):
						if 0 <= i < len(t) // 2:
							seq_ids.append(2 * index)
						elif len(t) // 2 <= i:
							seq_ids.append(2 * index + 1)
				x_row = copy.deepcopy(X[index][s:][cycle_arr[0][0]:cycle_arr[-1][-1]])
				if type=='Train':
					t = [x_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(x_row) - overlap) // (overlap // 2) + 1)]
				elif s == 0:
					t = [x_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(x_row) // overlap)]
				else:
					continue
				person = label[index]
				if person not in ids.keys():
					ids[person] = []
				if len(t) > 0:
					ids[person].extend([i + frames_cnt for i in range(len(t))])
				frame_id.extend([person for i in range(len(t))])
				frames_cnt += len(t)
				if len(t) > 0:
					t = sum(t, [])
					x_source.extend(t)
				y_row = copy.deepcopy(Y[index][s:][cycle_arr[0][0]:cycle_arr[-1][-1]])

				if type == 'Train':
					t = [y_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(y_row) - overlap) // (overlap // 2) + 1)]
				elif s==0:
					t = [y_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(y_row) // overlap)]
				else:
					continue
				if len(t) > 0:
					t = sum(t, [])
					y_source.extend(t)
		x_source = np.array(x_source)
		y_source = np.array(y_source)
		z_source = np.array(z_source)
		if type == 'Train':
			save_dir += 'train_npy_data/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			np.save(save_dir + 'source_x_IAS_' + str(fr) + '.npy', x_source)
			np.save(save_dir + 'source_y_IAS_' + str(fr) + '.npy', y_source)
			np.save(save_dir + 'source_z_IAS_' + str(fr) + '.npy', z_source)
			np.save(save_dir + 'ids_IAS_' + str(fr) + '.npy', ids)
			np.save(save_dir + 'frame_id_IAS_' + str(fr) + '.npy', frame_id)
			np.save(save_dir + 'seq_id_IAS_' + str(fr) + '.npy', seq_ids)
		else:
			save_dir += 'test_npy_data/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			save_dir += type + '/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			np.save(save_dir + 't_source_x_IAS_' + str(fr) + '.npy', x_source)
			np.save(save_dir + 't_source_y_IAS_' + str(fr) + '.npy', y_source)
			np.save(save_dir + 't_source_z_IAS_' + str(fr) + '.npy', z_source)
			np.save(save_dir + 'ids_IAS_' + str(fr) + '.npy', ids)
			np.save(save_dir + 'frame_id_IAS_' + str(fr) + '.npy', frame_id)
			np.save(save_dir + 'seq_id_IAS_' + str(fr) + '.npy', seq_ids)
		print(x_source.shape, y_source.shape, z_source.shape, len(ids), len(frame_id), len(seq_ids), len(set(seq_ids)))
		print(len(big_cycles), big_cycles)
		print(len(small_cycles), small_cycles)

	get_npy_data(save_dir, X, Y, Z, label, type='Train')
	get_npy_data(save_dir, A_X, A_Y, A_Z, A_label, type='A')
	get_npy_data(save_dir, B_X, B_Y, B_Z, B_label, type='B')


	if type == "deepseek-ai/DeepSeek-V3":
		name = 'DeepSeek-V3'
	elif type == "deepseek-ai/DeepSeek-R1":
		name = 'DeepSeek-R1'
	elif type == 'Qwen/Qwen3-32B':
		name = 'Qwen3-32B'
	elif type == 'Qwen/Qwen3-235B-A22B':
		name = 'Qwen3-235B'
	elif type == 'gpt-4.1':
		client = OpenAI(
			api_key="xxx")
		name = type
	elif type == 'Gemini-2.5-pro':
		name = 'gemini-2.5-pro-preview-03-25'
		from google import genai

		client = genai.Client(api_key="xxx")

	if question_num == 1:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please shortly summarize the key gait attributes based on these positions." \
				" \n\n"
	elif question_num == 2:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"describe shortly how each body part (i.e., ‘head’, ‘hands’, ‘torso’, and ‘legs’)  moves in this gait cycle." \
				" \n\n"
	elif question_num == 22:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"describe shortly how each body part (i.e., ‘head’, ‘left hand’, 'right hand', ‘torso’, ‘left leg’, and 'right leg')  moves in this gait cycle." \
				" \n\n"
	elif question_num == 3:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"separate the gait into three phases (i.e., start, middle, end), and describe shortly how a person does such gait." \
				" \n\n"
	elif question_num == 33:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"separate the gait into four phases (i.e., start, stance phase, swing phase, end), and describe shortly how a person does such gait." \
				" \n\n"

	person_gait_sets_prompt = {}
	person_gait_sets_answer = {}
	person_gait_sets_reasoning = {}
	person_gait_sets_prompt_list = []
	person_gait_sets_answer_list = []
	person_gait_sets_reasoning_list = []

	total_num = len(Z)
	for index, zz_row in enumerate(Z):
		print('%d / %d, Label: %d' % (index, total_num, label[index]))
		if label[index] not in person_gait_sets_prompt.keys():
			person_gait_sets_prompt[label[index]] = []
			person_gait_sets_answer[label[index]] = []
			person_gait_sets_reasoning[label[index]] = []
		# extract gait cycle
		individual_seqs = copy.deepcopy(zz_row)
		individual_seqs = np.array(individual_seqs)
		end_num = individual_seqs.shape[0]
		cycle_arr = extract_cycle(left_foot=individual_seqs[:, 15], right_foot=individual_seqs[:, 19])

		if len(cycle_arr) == 0:
			continue

		cycle_points = []
		# extact three cycles in front, middle, back intervals
		for ind, cycle in enumerate(cycle_arr):
			if (cycle[0] <= individual_seqs.shape[0] // 2 < cycle[-1]):
				if cycle[-1] - cycle[0] > 100:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][
						0] > 100:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
						big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
						 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				elif cycle[-1] - cycle[0] < 10:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
							cycle_arr[ind + try_cnt][0] < 10:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
						small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					# print(try_cnt)
					# print([cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
					# 	   cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
						 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				else:
					cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
			elif cycle[0] >= individual_seqs.shape[0] // 2:
				if cycle[-1] - cycle[0] > 100:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][
						0] > 100:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
						big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0], cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				elif cycle[-1] - cycle[0] < 10:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
							cycle_arr[ind + try_cnt][0] < 10:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
						small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
						 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
					# print(try_cnt)
					# print([cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
					# 	   cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				else:
					cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
				break

		# z_row = copy.deepcopy(zz_row[cycle_arr[0][0]:cycle_arr[-1][-1]])

		z_row = copy.deepcopy(zz_row[cycle_arr[0][0]:cycle_arr[-1][-1]])
		y_row = copy.deepcopy(Y[index][cycle_arr[0][0]:cycle_arr[-1][-1]])
		x_row = copy.deepcopy(X[index][cycle_arr[0][0]:cycle_arr[-1][-1]])

		for cycle_index, cycle_interval in enumerate(cycle_points):
			pos_str = query
			cycle_seq = x_row[cycle_interval[0]:cycle_interval[1]]

			pos_str += 'X positions (Shape: %s):\n' % str(np.array(cycle_seq).shape)
			pos_str += '\n' + str(cycle_seq) + '\n\n'
			pos_str += 'Y positions (Shape: %s):\n' % str(np.array(cycle_seq).shape)
			pos_str += '\n' + str(y_row[cycle_interval[0]:cycle_interval[1]]) + '\n\n'
			pos_str += 'Z positions (Shape: %s):\n' % str(np.array(cycle_seq).shape)
			pos_str += '\n' + str(z_row[cycle_interval[0]:cycle_interval[1]]) + "\n\n Please respond with strictly less than 250 characters (including spaces), and keep the important numbers/values/text as much as possible " \
												"(e.g., remove '#', '*', '-', and other meaningless symbols)."

			person_gait_sets_prompt[label[index]].append(pos_str)
			person_gait_sets_prompt_list.append(pos_str)

			print(str(np.array(cycle_seq).shape))

			if type != 'Gemini-2.5-pro':
				messages = [{"role": "user", "content": pos_str}]
				# type = 'deepseek-reasoner'
				solved_flag = False
				while True:
					if solved_flag == True:
						break
					try:
						response = client.chat.completions.create(
							# model="deepseek-reasoner",
							model=type,
							messages=messages
						)
						# if type == 'deepseek-reasoner':
						if type == "deepseek-ai/DeepSeek-R1":
							reasoning_content = response.choices[0].message.reasoning_content
							person_gait_sets_reasoning[label[index]].append(reasoning_content)
							person_gait_sets_reasoning_list.append(reasoning_content)
						content = response.choices[0].message.content
						solved_flag = True
					except Exception as e:
						# print(e)
						# print('sleep and wait')
						time.sleep(10)
			elif type == 'Gemini-2.5-pro':
				solved_flag = False
				while True:
					if solved_flag == True:
						break
					try:
						response = client.models.generate_content(
							model=name, contents=pos_str
						)
						# print(response.text)
						content = response.text
						solved_flag = True
					except Exception as e:
						# print(e)
						# print('sleep and wait')
						time.sleep(10)

			person_gait_sets_answer[label[index]].append(content)
			person_gait_sets_answer_list.append(content)

			print(content)

	try:
		os.mkdir('./ques_' + str(question_num))
	except:
		pass
	np.save('ques_' + str(question_num) + '/IAS_prompt_dict_' + name + '.npy', person_gait_sets_prompt)
	np.save('ques_' + str(question_num) + '/IAS_answer_dict_' + name + '.npy', person_gait_sets_answer)

	np.save('ques_' + str(question_num) + '/IAS_prompt_list_' + name + '.npy', person_gait_sets_prompt_list)
	np.save('ques_' + str(question_num) + '/IAS_answer_list_' + name + '.npy', person_gait_sets_answer_list)

	# if type == 'deepseek-reasoner':
	if type == "deepseek-ai/DeepSeek-R1":
		np.save('ques_' + str(question_num) + '/IAS_reasoning_dict_' + name + '.npy', person_gait_sets_reasoning)
		np.save('ques_' + str(question_num) + '/IAS_reasoning_list_' + name + '.npy',
				person_gait_sets_reasoning_list)



def process_dataset_BIWI_cycle_turns(save_dir, fr=6):
	global overlap, time_steps, client
	preprocess_BIWI('Train')
	preprocess_BIWI('W')
	preprocess_BIWI('S')
	try:
		os.mkdir('Datasets/BIWI/')
	except:
		pass
	save_dir = 'Datasets/BIWI/' + save_dir
	try:
		os.mkdir(save_dir)
	except:
		pass
	global overlap, time_steps
	overlap = fr
	time_steps = fr
	X = np.load('./BIWI/Train_x.npy', allow_pickle=True)
	Y = np.load('./BIWI/Train_y.npy', allow_pickle=True)
	Z = np.load('./BIWI/Train_z.npy', allow_pickle=True)
	label = np.load('./BIWI/Train_label.npy', allow_pickle=True)

	W_X = np.load('./BIWI/Walking_x.npy', allow_pickle=True).tolist()
	W_Y = np.load('./BIWI/Walking_y.npy', allow_pickle=True).tolist()
	W_Z = np.load('./BIWI/Walking_z.npy', allow_pickle=True).tolist()
	W_label = np.load('./BIWI/Walking_label.npy', allow_pickle=True).tolist()

	S_X = np.load('./BIWI/Still_x.npy', allow_pickle=True).tolist()
	S_Y = np.load('./BIWI/Still_y.npy', allow_pickle=True).tolist()
	S_Z = np.load('./BIWI/Still_z.npy', allow_pickle=True).tolist()
	S_label = np.load('./BIWI/Still_label.npy', allow_pickle=True).tolist()


	def get_npy_data(save_dir, X, Y ,Z, label, type):
		print('Process %s data' % type)
		x_source = []
		y_source = []
		z_source = []
		frames_cnt = 0
		ids = {}
		frame_id = []
		seq_ids = []
		big_cycles = []
		small_cycles = []
		for s in range(0, time_steps):
			for index, zz_row in enumerate(Z):
				# extract gait cycle
				individual_seqs = copy.deepcopy(zz_row[s:])
				individual_seqs = np.array(individual_seqs)
				end_num = individual_seqs.shape[0]
				cycle_arr = extract_cycle(left_foot=individual_seqs[:, 15], right_foot=individual_seqs[:, 19])

				cycle_points = []

				# extact two cycles in the fist and last half intervals
				for ind, cycle in enumerate(cycle_arr):
					if (cycle[0] <= individual_seqs.shape[0] // 2 < cycle[-1]):
						if cycle[-1] - cycle[0] > 100:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
								 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						elif cycle[-1] - cycle[0] < 10:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
									cycle_arr[ind + try_cnt][0] < 10:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
								small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
								 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						else:
							cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
					elif cycle[0] >= individual_seqs.shape[0] // 2:
						if cycle[-1] - cycle[0] > 100:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0], cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						elif cycle[-1] - cycle[0] < 10:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
									cycle_arr[ind + try_cnt][0] < 10:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							# print(len(cycle_arr))
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
								small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
								 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						else:
							cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
						break

				try:
					z_row = copy.deepcopy(zz_row[s:][cycle_arr[0][0]:cycle_arr[-1][-1]])
				except:
					continue

				# print(len(z_row))

				# z_row = z_row[s:]
				if type == 'Train':
					t = [z_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(z_row) - overlap) // (overlap // 2) + 1)]
				elif s == 0:
					t = [z_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(z_row) // overlap)]
				else:
					continue

				if len(t) > 0:
					t = sum(t, [])
					z_source.extend(t)
					for i in range(len(t)):
						if 0 <= i < len(t) // 2:
							seq_ids.append(2 * index)
						elif len(t) // 2 <= i:
							seq_ids.append(2 * index + 1)

				x_row = copy.deepcopy(X[index][s:][cycle_arr[0][0]:cycle_arr[-1][-1]])

				if type=='Train':
					t = [x_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(x_row) - overlap) // (overlap // 2) + 1)]
				elif s == 0:
					t = [x_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(x_row) // overlap)]
				else:
					continue
				person = label[index]
				if person not in ids.keys():
					ids[person] = []
				if len(t) > 0:
					ids[person].extend([i + frames_cnt for i in range(len(t))])
				frame_id.extend([person for i in range(len(t))])
				frames_cnt += len(t)

				if len(t) > 0:
					t = sum(t, [])
					x_source.extend(t)

				y_row = copy.deepcopy(Y[index][s:][cycle_arr[0][0]:cycle_arr[-1][-1]])


				if type == 'Train':
					t = [y_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(y_row) - overlap) // (overlap // 2) + 1)]
				elif s==0:
					t = [y_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(y_row) // overlap)]
				else:
					continue

				if len(t) > 0:
					t = sum(t, [])
					y_source.extend(t)

		x_source = np.array(x_source)
		y_source = np.array(y_source)
		z_source = np.array(z_source)

		if type == 'Train':
			save_dir += 'train_npy_data/'
			try:
				os.mkdir(save_dir)
			except:
				pass

			np.save(save_dir + 'source_x_BIWI_' + str(fr) + '.npy', x_source)
			np.save(save_dir + 'source_y_BIWI_' + str(fr) + '.npy', y_source)
			np.save(save_dir + 'source_z_BIWI_' + str(fr) + '.npy', z_source)
			np.save(save_dir + 'ids_BIWI_' + str(fr) + '.npy', ids)
			np.save(save_dir + 'frame_id_BIWI_' + str(fr) + '.npy', frame_id)
			np.save(save_dir + 'seq_id_BIWI_' + str(fr) + '.npy', seq_ids)
		else:
			save_dir += 'test_npy_data/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			save_dir += type + '/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			np.save(save_dir + 't_source_x_BIWI_' + str(fr) + '.npy', x_source)
			np.save(save_dir + 't_source_y_BIWI_' + str(fr) + '.npy', y_source)
			np.save(save_dir + 't_source_z_BIWI_' + str(fr) + '.npy', z_source)
			np.save(save_dir + 'ids_BIWI_' + str(fr) + '.npy', ids)
			np.save(save_dir + 'frame_id_BIWI_' + str(fr) + '.npy', frame_id)
			np.save(save_dir + 'seq_id_BIWI_' + str(fr) + '.npy', seq_ids)
		print(x_source.shape, y_source.shape, z_source.shape, len(ids), len(frame_id), len(seq_ids), len(set(seq_ids)))
		print(len(big_cycles), big_cycles)
		print(len(small_cycles), small_cycles)

	get_npy_data(save_dir, X, Y, Z, label, type='Train')
	get_npy_data(save_dir, W_X, W_Y, W_Z, W_label, type='Walking')
	get_npy_data(save_dir, S_X, S_Y, S_Z, S_label, type='Still')

	if type == "deepseek-ai/DeepSeek-V3":
		name = 'DeepSeek-V3'
	elif type == "deepseek-ai/DeepSeek-R1":
		name = 'DeepSeek-R1'
	elif type == 'Qwen/Qwen3-32B':
		name = 'Qwen3-32B'
	elif type == 'Qwen/Qwen3-235B-A22B':
		name = 'Qwen3-235B'
	elif type == 'gpt-4.1':
		client = OpenAI(
			api_key="xxx")
		name = type
	elif type == 'Gemini-2.5-pro':
		name = 'gemini-2.5-pro-preview-03-25'
		from google import genai

		client = genai.Client(api_key="xxx")


	if question_num == 1:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please shortly summarize the key gait attributes based on these positions." \
				" \n\n"
	elif question_num == 2:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"describe shortly how each body part (i.e., ‘head’, ‘hands’, ‘torso’, and ‘legs’)  moves in this gait cycle." \
				" \n\n"
	elif question_num == 22:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"describe shortly how each body part (i.e., ‘head’, ‘left hand’, 'right hand', ‘torso’, ‘left leg’, and 'right leg')  moves in this gait cycle." \
				" \n\n"
	elif question_num == 3:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"separate the gait into three phases (i.e., start, middle, end), and describe shortly how a person does such gait." \
				" \n\n"
	elif question_num == 33:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 20 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"separate the gait into four phases (i.e., start, stance phase, swing phase, end), and describe shortly how a person does such gait." \
				" \n\n"

	person_gait_sets_prompt = {}
	person_gait_sets_answer = {}
	person_gait_sets_reasoning = {}
	person_gait_sets_prompt_list = []
	person_gait_sets_answer_list = []
	person_gait_sets_reasoning_list = []

	total_num = len(Z)
	for index, zz_row in enumerate(Z):
		print('%d / %d, Label: %d' % (index, total_num, label[index]))
		if label[index] not in person_gait_sets_prompt.keys():
			person_gait_sets_prompt[label[index]] = []
			person_gait_sets_answer[label[index]] = []
			person_gait_sets_reasoning[label[index]] = []


		# extract gait cycle
		individual_seqs = copy.deepcopy(zz_row)
		individual_seqs = np.array(individual_seqs)
		end_num = individual_seqs.shape[0]
		cycle_arr = extract_cycle(left_foot=individual_seqs[:, 15], right_foot=individual_seqs[:, 19])

		if len(cycle_arr) == 0:
			continue

		cycle_points = []
		# extact three cycles in front, middle, back intervals
		for ind, cycle in enumerate(cycle_arr):
			if (cycle[0] <= individual_seqs.shape[0] // 2 < cycle[-1]):
				if cycle[-1] - cycle[0] > 100:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][
						0] > 100:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
						big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
						 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				elif cycle[-1] - cycle[0] < 10:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
							cycle_arr[ind + try_cnt][0] < 10:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
						small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					# print(try_cnt)
					# print([cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
					# 	   cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
						 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				else:
					cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
			elif cycle[0] >= individual_seqs.shape[0] // 2:
				if cycle[-1] - cycle[0] > 100:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][
						0] > 100:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
						big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0], cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				elif cycle[-1] - cycle[0] < 10:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
							cycle_arr[ind + try_cnt][0] < 10:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
						small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
						 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])

				else:
					cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
				break



		z_row = copy.deepcopy(zz_row[cycle_arr[0][0]:cycle_arr[-1][-1]])
		y_row = copy.deepcopy(Y[index][cycle_arr[0][0]:cycle_arr[-1][-1]])
		x_row = copy.deepcopy(X[index][cycle_arr[0][0]:cycle_arr[-1][-1]])

		for cycle_index, cycle_interval in enumerate(cycle_points):
			pos_str = query

			cycle_seq = x_row[cycle_interval[0]:cycle_interval[1]]

			pos_str += 'X positions (Shape: %s):\n' % str(np.array(cycle_seq).shape)

			pos_str += '\n' + str(cycle_seq) + '\n\n'

			pos_str += 'Y positions (Shape: %s):\n' % str(np.array(cycle_seq).shape)
			pos_str += '\n' + str(y_row[cycle_interval[0]:cycle_interval[1]]) + '\n\n'
			pos_str += 'Z positions (Shape: %s):\n' % str(np.array(cycle_seq).shape)
			pos_str += '\n' + str(z_row[cycle_interval[0]:cycle_interval[1]]) + "\n\n Please respond with strictly less than 250 characters (including spaces), and keep the important numbers/values/text as much as possible " \
												"(e.g., remove '#', '*', '-', and other meaningless symbols)."

			person_gait_sets_prompt[label[index]].append(pos_str)
			person_gait_sets_prompt_list.append(pos_str)

			print(str(np.array(cycle_seq).shape))

			if type != 'Gemini-2.5-pro':
				messages = [{"role": "user", "content": pos_str}]
				# type = 'deepseek-reasoner'
				solved_flag = False
				while True:
					if solved_flag == True:
						break
					try:
						response = client.chat.completions.create(
							# model="deepseek-reasoner",
							model=type,
							messages=messages
						)
						# if type == 'deepseek-reasoner':
						if type == "deepseek-ai/DeepSeek-R1":
							reasoning_content = response.choices[0].message.reasoning_content
							person_gait_sets_reasoning[label[index]].append(reasoning_content)
							person_gait_sets_reasoning_list.append(reasoning_content)
						content = response.choices[0].message.content
						solved_flag = True
					except Exception as e:
						# print(e)
						# print('sleep and wait')
						time.sleep(10)
			elif type == 'Gemini-2.5-pro':
				solved_flag = False
				while True:
					if solved_flag == True:
						break
					try:
						response = client.models.generate_content(
							model=name, contents=pos_str
						)
						# print(response.text)
						content = response.text
						solved_flag = True
					except Exception as e:
						# print(e)
						# print('sleep and wait')
						time.sleep(10)

			person_gait_sets_answer[label[index]].append(content)
			person_gait_sets_answer_list.append(content)

			print(content)


	try:
		os.mkdir('./ques_' + str(question_num))
	except:
		pass
	np.save('ques_' + str(question_num) + '/BIWI_prompt_dict_' + name + '.npy', person_gait_sets_prompt)
	np.save('ques_' + str(question_num) + '/BIWI_answer_dict_' + name + '.npy', person_gait_sets_answer)

	np.save('ques_' + str(question_num) + '/BIWI_prompt_list_' + name + '.npy', person_gait_sets_prompt_list)
	np.save('ques_' + str(question_num) + '/BIWI_answer_list_' + name + '.npy', person_gait_sets_answer_list)

	# if type == 'deepseek-reasoner':
	if type == "deepseek-ai/DeepSeek-R1":
		np.save('ques_' + str(question_num) + '/BIWI_reasoning_dict_' + name + '.npy', person_gait_sets_reasoning)
		np.save('ques_' + str(question_num) + '/BIWI_reasoning_list_' + name + '.npy',
				person_gait_sets_reasoning_list)




def process_dataset_3DGait_D_triple_cycle_turns(save_dir, fr=6):
	global overlap, time_steps, client
	try:
		os.mkdir('Datasets/3DGait_D3/')
	except:
		pass
	save_dir = 'Datasets/3DGait_D3/' + save_dir
	try:
		os.mkdir(save_dir)
	except:
		pass
	overlap = fr
	time_steps = fr
	a = '3DGait/3DGait_diag/'
	p_dir = os.listdir(a)
	label = []
	X = []
	Y = []
	Z = []
	gal_label = []
	gal_X = []
	gal_Y = []
	gal_Z = []
	pro_label = []
	pro_X = []
	pro_Y = []
	pro_Z = []
	turns_cnt = 0
	for index, p in enumerate(p_dir):
		if 'Diag' not in p:
			continue
		# print(p)
		p_num = int(p.split('Diag')[1])
		data_dir = a + p
		fold_dir = os.listdir(data_dir)
		fold_dir = sorted(fold_dir)

		if len(fold_dir) == 3:
			# only 3 txt, for train (1) + probe (1) + gallery (1)
			rand_seq_nums = [turns_cnt % len(fold_dir), (turns_cnt + 1) % len(fold_dir)]
			gal_seq_num = [rand_seq_nums[0]]
			pro_seq_num = [rand_seq_nums[1]]
			print('Diag Cls: %d | Gallery Seqs: %d | Probe Seq: %d | Total Seq: %d' % (
			p_num, gal_seq_num[0], pro_seq_num, len(fold_dir)))
		elif len(fold_dir) // 3 >= 4:
			rand_seq_nums = [turns_cnt % len(fold_dir), (turns_cnt + 1) % len(fold_dir),
							 (turns_cnt + 2) % len(fold_dir), (turns_cnt + 3) % len(fold_dir), (turns_cnt + 4) % len(fold_dir),  (turns_cnt + 5) % len(fold_dir)]
			gal_seq_num = rand_seq_nums[:3]
			pro_seq_num = rand_seq_nums[3:]
			print('Diag Cls: %d | Gallery Seqs: %d, %d, %d | Probe Seq: %d, %d, %d | Total Seq: %d' % (p_num, gal_seq_num[0], gal_seq_num[1], gal_seq_num[2], pro_seq_num[0], pro_seq_num[1], pro_seq_num[2], len(fold_dir)))
		else:
			rand_seq_nums = [turns_cnt % len(fold_dir), (turns_cnt + 1) % len(fold_dir),
							 (turns_cnt + 2) % len(fold_dir), (turns_cnt + 3) % len(fold_dir)]
			gal_seq_num = rand_seq_nums[:2]
			pro_seq_num = rand_seq_nums[2:4]
			print('Diag Cls: %d | Gallery Seqs: %d, %d| Probe Seq: %d, %d | Total Seq: %d' % (p_num, gal_seq_num[0], gal_seq_num[1], pro_seq_num[0], pro_seq_num[1], len(fold_dir)))
		turns_cnt += 1
		for seq_num, txt_ind in enumerate(fold_dir):
			with open(a + p + '/' + txt_ind, 'r') as f:
				lines = f.readlines()
				x = []
				y = []
				z = []
				x_t = []
				y_t = []
				z_t = []
				cnt = 0
				for line in lines:
					coors = line.split(';')[1:]
					x_t.append(float(coors[0]))
					y_t.append(float(coors[1]))
					z_t.append(float(coors[2]))
					cnt += 1
					if cnt % 25 == 0:
						x.append(x_t)
						y.append(y_t)
						z.append(z_t)
						x_t = []
						y_t = []
						z_t = []
			# multi-class -> triple classes
			if  p_num == 1 or p_num == 3:
				p_num = 1
			elif p_num == 2 or p_num == 4:
				p_num = 2
			if seq_num not in rand_seq_nums:
				X.append(x[clip_num:-clip_num])
				Y.append(y[clip_num:-clip_num])
				Z.append(z[clip_num:-clip_num])
				label.append(p_num)
			elif seq_num in gal_seq_num:
				gal_X.append(x[clip_num:-clip_num])
				gal_Y.append(y[clip_num:-clip_num])
				gal_Z.append(z[clip_num:-clip_num])
				gal_label.append(p_num)
			elif seq_num in pro_seq_num:
				pro_X.append(x[clip_num:-clip_num])
				pro_Y.append(y[clip_num:-clip_num])
				pro_Z.append(z[clip_num:-clip_num])
				pro_label.append(p_num)


	# exit()

	def get_npy_data(save_dir, X, Y ,Z, label, type):
		print('Process %s data' % type)
		x_source = []
		y_source = []
		z_source = []
		# x_target = []
		# y_target = []
		# z_target = []
		frames_cnt = 0
		ids = {}
		frame_id = []
		seq_ids = []
		big_cycles = []
		small_cycles = []
		for s in range(0, 1):
			for index, zz_row in enumerate(Z):
				# extract gait cycle
				individual_seqs = copy.deepcopy(zz_row[s:])
				individual_seqs = np.array(individual_seqs)
				end_num = individual_seqs.shape[0]
				cycle_arr = extract_cycle(left_foot=individual_seqs[:, 15], right_foot=individual_seqs[:, 19])

				# print(cycle_arr)
				# exit()
				cycle_points = []

				# extact two cycles in the fist and last half intervals
				for ind, cycle in enumerate(cycle_arr):
					if (cycle[0] <= individual_seqs.shape[0] // 2 < cycle[-1]):
						if cycle[-1] - cycle[0] > 100:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
								 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						elif cycle[-1] - cycle[0] < 10:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
									cycle_arr[ind + try_cnt][0] < 10:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
								small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
								 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						else:
							cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
					elif cycle[0] >= individual_seqs.shape[0] // 2:
						if cycle[-1] - cycle[0] > 100:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
								big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0], cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						elif cycle[-1] - cycle[0] < 10:
							try_cnt = 0
							while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
									cycle_arr[ind + try_cnt][0] < 10:
								try_cnt += 1
							if ind + try_cnt >= len(cycle_arr):
								try_cnt -= 1
							# print(len(cycle_arr))
							if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
								small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
							cycle_points.append(
								[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
								 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
						else:
							cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
						break

				try:
					z_row = copy.deepcopy(zz_row[s:][cycle_arr[0][0]:cycle_arr[-1][-1]])
				except:
					continue


				if type == 'Train':
					t = [z_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(z_row) - overlap) // (overlap // 2) + 1)]
				elif s == 0:
					t = [z_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(z_row) // overlap)]
				else:
					continue


				if len(t) > 0:
					t = sum(t, [])
					z_source.extend(t)
					for i in range(len(t)):
						if 0 <= i < len(t) // 2:
							seq_ids.append(2 * index)
						elif len(t) // 2 <= i:
							seq_ids.append(2 * index + 1)

				x_row = copy.deepcopy(X[index][s:][cycle_arr[0][0]:cycle_arr[-1][-1]])

				if type=='Train':
					t = [x_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(x_row) - overlap) // (overlap // 2) + 1)]
				elif s == 0:
					t = [x_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(x_row) // overlap)]
				else:
					continue
				person = label[index]
				if person not in ids.keys():
					ids[person] = []
				if len(t) > 0:
					ids[person].extend([i + frames_cnt for i in range(len(t))])
				frame_id.extend([person for i in range(len(t))])
				frames_cnt += len(t)
				if len(t) > 0:
					t = sum(t, [])
					x_source.extend(t)

				y_row = copy.deepcopy(Y[index][s:][cycle_arr[0][0]:cycle_arr[-1][-1]])

				if type == 'Train':
					t = [y_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(y_row) - overlap) // (overlap // 2) + 1)]
				elif s==0:
					t = [y_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(y_row) // overlap)]
				else:
					continue

				if len(t) > 0:
					t = sum(t, [])
					y_source.extend(t)

		x_source = np.array(x_source)
		y_source = np.array(y_source)
		z_source = np.array(z_source)

		if type == 'Train':
			save_dir += 'train_npy_data/'
			try:
				os.mkdir(save_dir)
			except:
				pass

			np.save(save_dir + 'source_x_3DGait_D3_' + str(fr) + '.npy', x_source)
			np.save(save_dir + 'source_y_3DGait_D3_' + str(fr) + '.npy', y_source)
			np.save(save_dir + 'source_z_3DGait_D3_' + str(fr) + '.npy', z_source)

			np.save(save_dir + 'ids_3DGait_D3_' + str(fr) + '.npy', ids)
			np.save(save_dir + 'frame_id_3DGait_D3_' + str(fr) + '.npy', frame_id)
			np.save(save_dir + 'seq_id_3DGait_D3_' + str(fr) + '.npy', seq_ids)
		else:
			save_dir += 'test_npy_data/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			save_dir += type + '/'
			try:
				os.mkdir(save_dir)
			except:
				pass

			np.save(save_dir + 't_source_x_3DGait_D3_' + str(fr) + '.npy', x_source)
			np.save(save_dir + 't_source_y_3DGait_D3_' + str(fr) + '.npy', y_source)
			np.save(save_dir + 't_source_z_3DGait_D3_' + str(fr) + '.npy', z_source)
			np.save(save_dir + 'ids_3DGait_D3_' + str(fr) + '.npy', ids)
			np.save(save_dir + 'frame_id_3DGait_D3_' + str(fr) + '.npy', frame_id)
			np.save(save_dir + 'seq_id_3DGait_D3_' + str(fr) + '.npy', seq_ids)
		print(x_source.shape, y_source.shape, z_source.shape, len(ids), len(frame_id), len(seq_ids), len(set(seq_ids)))
		print(len(big_cycles), big_cycles)
		print(len(small_cycles), small_cycles)

	get_npy_data(save_dir, X, Y, Z, label, type='Train')
	get_npy_data(save_dir, gal_X, gal_Y, gal_Z, gal_label, type='gallery')
	get_npy_data(save_dir, pro_X, pro_Y, pro_Z, pro_label, type='probe')

	if type == "deepseek-ai/DeepSeek-V3":
		name = 'DeepSeek-V3'
	elif type == "deepseek-ai/DeepSeek-R1":
		name = 'DeepSeek-R1'
	elif type == 'Qwen/Qwen3-32B':
		name = 'Qwen3-32B'
	elif type == 'Qwen/Qwen3-235B-A22B':
		name = 'Qwen3-235B'
	elif type == 'gpt-4.1':
		client = OpenAI(
			api_key="xxx")
		name = type
	elif type == 'Gemini-2.5-pro':
		name = 'gemini-2.5-pro-preview-03-25'
		from google import genai

		client = genai.Client(api_key="xxx")

	if question_num == 1:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please shortly summarize the key gait attributes based on these positions." \
				" \n\n"
	elif question_num == 2:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"describe shortly how each body part (i.e., ‘head’, ‘hands’, ‘torso’, and ‘legs’)  moves in this gait cycle." \
				" \n\n"
	elif question_num == 22:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"describe shortly how each body part (i.e., ‘head’, ‘left hand’, 'right hand', ‘torso’, ‘left leg’, and 'right leg')  moves in this gait cycle." \
				" \n\n"
	elif question_num == 3:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"separate the gait into three phases (i.e., start, middle, end), and describe shortly how a person does such gait." \
				" \n\n"
	elif question_num == 33:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19'" \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please " \
				"separate the gait into four phases (i.e., start, stance phase, swing phase, end), and describe shortly how a person does such gait." \
				" \n\n"

	person_gait_sets_prompt = {}
	person_gait_sets_answer = {}
	person_gait_sets_reasoning = {}
	person_gait_sets_prompt_list = []
	person_gait_sets_answer_list = []
	person_gait_sets_reasoning_list = []

	total_num = len(Z)
	for index, zz_row in enumerate(Z):
		print('%d / %d, Label: %d' % (index, total_num, label[index]))
		if label[index] not in person_gait_sets_prompt.keys():
			person_gait_sets_prompt[label[index]] = []
			person_gait_sets_answer[label[index]] = []
			person_gait_sets_reasoning[label[index]] = []

		# extract gait cycle
		individual_seqs = copy.deepcopy(zz_row)
		individual_seqs = np.array(individual_seqs)
		end_num = individual_seqs.shape[0]
		cycle_arr = extract_cycle(left_foot=individual_seqs[:, 15], right_foot=individual_seqs[:, 19])

		if len(cycle_arr) == 0:
			continue

		cycle_points = []
		# extact three cycles in front, middle, back intervals
		for ind, cycle in enumerate(cycle_arr):
			if (cycle[0] <= individual_seqs.shape[0] // 2 < cycle[-1]):
				if cycle[-1] - cycle[0] > 100:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][
						0] > 100:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
						big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
						 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				elif cycle[-1] - cycle[0] < 10:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
							cycle_arr[ind + try_cnt][0] < 10:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
						small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
						 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				else:
					cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
			elif cycle[0] >= individual_seqs.shape[0] // 2:
				if cycle[-1] - cycle[0] > 100:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][
						0] > 100:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] > 100:
						big_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0], cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				elif cycle[-1] - cycle[0] < 10:
					try_cnt = 0
					while ind + try_cnt < len(cycle_arr) and cycle_arr[ind + try_cnt][-1] - \
							cycle_arr[ind + try_cnt][0] < 10:
						try_cnt += 1
					if ind + try_cnt >= len(cycle_arr):
						try_cnt -= 1
					if cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0] < 10:
						small_cycles.append(cycle_arr[ind + try_cnt][-1] - cycle_arr[ind + try_cnt][0])
					cycle_points.append(
						[cycle_arr[ind + try_cnt][0] - cycle_arr[0][0],
						 cycle_arr[ind + try_cnt][-1] - cycle_arr[0][0]])
				else:
					cycle_points.append([cycle[0] - cycle_arr[0][0], cycle[-1] - cycle_arr[0][0]])
				break


		z_row = copy.deepcopy(zz_row[cycle_arr[0][0]:cycle_arr[-1][-1]])
		y_row = copy.deepcopy(Y[index][cycle_arr[0][0]:cycle_arr[-1][-1]])
		x_row = copy.deepcopy(X[index][cycle_arr[0][0]:cycle_arr[-1][-1]])

		for cycle_index, cycle_interval in enumerate(cycle_points):
			pos_str = query
			cycle_seq = x_row[cycle_interval[0]:cycle_interval[1]]

			pos_str += 'X positions (Shape: %s):\n' % str(np.array(cycle_seq).shape)
			pos_str += '\n' + str(cycle_seq) + '\n\n'
			pos_str += 'Y positions (Shape: %s):\n' % str(np.array(cycle_seq).shape)
			pos_str += '\n' + str(y_row[cycle_interval[0]:cycle_interval[1]]) + '\n\n'
			pos_str += 'Z positions (Shape: %s):\n' % str(np.array(cycle_seq).shape)
			pos_str += '\n' + str(z_row[cycle_interval[0]:cycle_interval[
				1]]) + "\n\n Please respond with strictly less than 250 characters (including spaces), and keep the important numbers/values/text as much as possible " \
					   "(e.g., remove '#', '*', '-', and other meaningless symbols)."

			person_gait_sets_prompt[label[index]].append(pos_str)
			person_gait_sets_prompt_list.append(pos_str)

			print(str(np.array(cycle_seq).shape))

			if type != 'Gemini-2.5-pro':
				messages = [{"role": "user", "content": pos_str}]
				# type = 'deepseek-reasoner'
				solved_flag = False
				while True:
					if solved_flag == True:
						break
					try:
						response = client.chat.completions.create(
							# model="deepseek-reasoner",
							model=type,
							messages=messages
						)
						# if type == 'deepseek-reasoner':
						if type == "deepseek-ai/DeepSeek-R1":
							reasoning_content = response.choices[0].message.reasoning_content
							person_gait_sets_reasoning[label[index]].append(reasoning_content)
							person_gait_sets_reasoning_list.append(reasoning_content)
						content = response.choices[0].message.content
						solved_flag = True
					except Exception as e:
						# print(e)
						# print('sleep and wait')
						time.sleep(10)
			elif type == 'Gemini-2.5-pro':
				solved_flag = False
				while True:
					if solved_flag == True:
						break
					try:
						response = client.models.generate_content(
							model=name, contents=pos_str
						)
						# print(response.text)
						content = response.text
						solved_flag = True
					except Exception as e:
						# print(e)
						# print('sleep and wait')
						time.sleep(10)

			person_gait_sets_answer[label[index]].append(content)
			person_gait_sets_answer_list.append(content)

			print(content)

	exit()

	try:
		os.mkdir('./ques_' + str(question_num))
	except:
		pass
	np.save('ques_' + str(question_num) + '/3DGait_D3_prompt_dict_' + name + '.npy', person_gait_sets_prompt)
	np.save('ques_' + str(question_num) + '/3DGait_D3_answer_dict_' + name + '.npy', person_gait_sets_answer)

	np.save('ques_' + str(question_num) + '/3DGait_D3_prompt_list_' + name + '.npy', person_gait_sets_prompt_list)
	np.save('ques_' + str(question_num) + '/3DGait_D3_answer_list_' + name + '.npy', person_gait_sets_answer_list)

	# if type == 'deepseek-reasoner':
	if type == "deepseek-ai/DeepSeek-R1":
		np.save('ques_' + str(question_num) + '/3DGait_D3_reasoning_dict_' + name + '.npy', person_gait_sets_reasoning)
		np.save('ques_' + str(question_num) + '/3DGait_D3_reasoning_list_' + name + '.npy',
				person_gait_sets_reasoning_list)


if __name__ == '__main__':
	import sys
	dataset, type, question_num = sys.argv[1], sys.argv[2], int(sys.argv[3])
	# dataset, type, question_num = 'KS20', 'deepseek-ai/DeepSeek-V3', 1
	try:
		os.mkdir('Datasets')
	except:
		pass

	f = 12
	if dataset == 'KS20':
		process_dataset_KS20_cycle_turns(str(f) + '/', f)
	elif dataset == 'KGBD':
		process_dataset_KGBD_cycle_turns(str(f) + '/', f)
	elif dataset == 'IAS':
		process_dataset_IAS_cycle_turns(str(f) + '/', f)
	elif dataset == 'BIWI':
		process_dataset_BIWI_cycle_turns(str(f) + '/', f)
	elif dataset == '3DGait_D3':
		process_dataset_3DGait_D_triple_cycle_turns(str(f) + '/', f)
	exit()

