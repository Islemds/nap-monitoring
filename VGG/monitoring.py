import warnings
import numpy as np
import glob
import math
import torch

from helpers import AFs
from nap import NAP
from nn_builder import ONNXReader
from napath import NAPath

from read_data import image_processing


class Monitor:
    """The monitor class is used to checck if the input image's predection class matches the class of the closest NAPath (NAP)
    """
    def __init__(self, nap_list=[], napath_list=[], input=None, nn_model=None):
        self.nap_list = nap_list # list of precomputed NAPs for comparaison during monitoring
        self.napath_list = napath_list
        self.input = input # Path To Our New Image to monitor
        self.nn_model = nn_model 
    
    def send_NAP_alarm(self, h_size, cur_class, rate_actives, verbos=False):
        """This method checks if the input image's predicted class matches the class of the cloest NAP, raising an alarm if they differ.

        Args:
            h_size (list): the size of the hidden layer
            rate_actives (float): p value (the rate of ative nodes in NAP).
            verbos (bool, optional): Defaults to False.
        """
        # get the closest nap to the input img
        closest_nap, sim, similarity, nap_x, noises = self.get_closest_nap(self.input, h_size, cur_class=cur_class, rate_actives=rate_actives)
        # nap_x: est le nap de l'image de test
        # closest_nap; c'est le NAP le plus proche du NAP de notre image d'entrÃ©e
       
        # get the predicted class of the input img using the model.
        x = image_processing(self.input)
        with torch.no_grad():
            y = self.nn_model.feedforward(x, self.nn_model.af)
        
        x_class = np.argmax(y)
        
        # check if the predicted class matches the class of the closest NAP.
        alarme = False
        if (x_class != closest_nap.classe):
            alarme = True
            if verbos:
                print(f"The nn_model classifies the input {self.input} as class {x_class}. According to NAP, the class is: {nap_x.classe}.")
        else:
            alarme = False
            if verbos:
                print("The input {self.input} is of class {x_class}, and follows its NAP !!!")
        
        return alarme, closest_nap.classe, x_class, similarity, nap_x, noises
    
    def get_closest_nap(self, input, h_size, cur_class, rate_actives):
        """get the closest nap to a given input image.

        Args:
            input (str):
            h_size (lst):
            rate_actives (float):

        Returns:
            return the closest nao to the input img.
        """
        similarity = []; noises = []
        # here we'll initialize the closest nap as the first nap the nap_list, p_old will represent the minimum distance.
        p_old, nap_x = Monitor.calc_nap_similarity(h_size, self.nap_list[0], self.nn_model, input, cur_class=cur_class, rate_actives=rate_actives)
        noise = Monitor.calc_nap_noise(h_size, self.nap_list[0], self.nn_model, input, cur_class=cur_class, rate_actives=rate_actives)
        closest_nap = self.nap_list[0]
        similarity.append(p_old)
        noises.append(noise)
        for i in range(1, len(self.nap_list)):  
            nap = self.nap_list[i]
            # compute the distance between the current nap and the input img.
            p_cur, nap_x = Monitor.calc_nap_similarity(h_size, nap, self.nn_model, input, cur_class=cur_class, rate_actives=rate_actives)
            noise = Monitor.calc_nap_noise(h_size, nap, self.nn_model, input, cur_class=cur_class, rate_actives=rate_actives)
            similarity.append(p_cur)
            noises.append(noise)
            
        #  maximum similarity value
        max_similarity = max(similarity)
        
        # indices of all NAPs with the maximum similarity value
        max_indices = [i for i, x in enumerate(similarity) if x == max_similarity]

        # if there's only one NAP with the maximum similarity value, choose that one
        if len(max_indices) == 1:
            closest_nap = self.nap_list[max_indices[0]]
            p_old = max_similarity
            noise = noises[max_indices[0]]
        # if there are multiple NAPs with the maximum similarity value, choose the one with the minimum noise value
        else:
            min_noise = min([noises[i] for i in max_indices])
            min_noise_indices = [i for i in max_indices if noises[i] == min_noise]
            closest_nap = self.nap_list[min_noise_indices[0]]
            p_old = max_similarity
            noise = min_noise
                
        return closest_nap, p_old, similarity, nap_x, noises
    
    @staticmethod
    def compare_twoNaps(nap1, nap2):
        """This method is used to compare two NAPs

        Args:
            nap1 (napath): 
            nap2 (napath):

        Returns:
            the method returns the number of commun active and inactive nodes.
        """
        commun_actives = 0
        commun_inactives = 0
        
        for i in range(len(nap1.active_nodes)):
            n1 = nap1.active_nodes[i]
            n2 = nap2.active_nodes[i]
            # the intersection of the two active nodes
            commun_actives += len(set(n1).intersection(n2))
            
        for i in range(len(nap1.inactive_nodes)):
            n1 = nap1.inactive_nodes[i]
            n2 = nap2.inactive_nodes[i]
            # the intersection of the two inactive nodes
            commun_inactives += len(set(n1).intersection(n2))
            
        return commun_actives, commun_inactives
    
    @staticmethod
    def calc_nap_similarity(h_size, nap, nn, input, cur_class, rate_actives):
        """calculates tha similarity between the NAP of the input image and the saved NAPs

        Args:
            h_size (list): 
            nap (NAP): nap used for comparaison.
            nn (object): 
            input (str): path of the input img.
            rate_actives (float, optional)

        Returns:
            return the similarity score between the two NAPs
        """
        nap_x = NAP()
        # get the NAPs of the input img.
        nap_x.get_NAPs_tab_imgs(nn=nn, h_size=h_size,tab_imgs=[input], cur_class=-1, verbos=False)
        
        nb_active_nodes = NAP.calc_nb_nodes(nap.active_nodes)
        nb_inactive_nodes = NAP.calc_nb_nodes(nap.inactive_nodes)
        
        actives, inactives = Monitor.compare_twoNaps(nap, nap_x)
        
        if nb_active_nodes == 0:
            r_cmn_active = 0
        else:
            r_cmn_active = 1.0*actives/nb_active_nodes
        if nb_inactive_nodes == 0:
            r_cmn_inactive = 0
        else:
            r_cmn_inactive = 1.0*inactives / nb_inactive_nodes
        
        sim = rate_actives * r_cmn_active + (1 - rate_actives) * r_cmn_inactive
        sim = float(f"{sim:.3f}")
        
        return sim, nap_x
    
    @staticmethod
    def calc_nap_noise(h_size, nap, nn, input, cur_class, rate_actives):
        
        nap_x = NAP()
        # get the NAPs of the input img.
        nap_x.get_NAPs_tab_imgs(nn=nn, h_size=h_size,tab_imgs=[input], cur_class=-1, verbos=False)
        
        # Get active and inactive nodes for the input image
        nb_active_nodes_input = NAP.calc_nb_nodes(nap_x.active_nodes)
        nb_inactive_nodes_input = NAP.calc_nb_nodes(nap_x.inactive_nodes)
        
        # Get active and inactive nodes for the cur_class
        nb_active_nodes = NAP.calc_nb_nodes(nap.active_nodes)
        nb_inactive_nodes = NAP.calc_nb_nodes(nap.inactive_nodes)
        
        actives, inactives = Monitor.compare_twoNaps(nap, nap_x)
        
        all_nodes = sum(h_size)
        
        if all_nodes == nb_active_nodes:
            active_noise = 0
        else:
            active_noise = (nb_active_nodes_input - actives) / (all_nodes - nb_active_nodes)
        
        if all_nodes == nb_inactive_nodes:
            inactive_noise = 0
        else:
            inactive_noise = (nb_inactive_nodes_input - inactives) / (all_nodes - nb_inactive_nodes)
            
        noise = rate_actives * active_noise + (1-rate_actives) * inactive_noise
        noise = float(f"{noise:.3f}")
        return noise

    ############## For NAPath #################

    # def send_alarm_napath(self, h_size, cur_class, rate_actives, verbos=False):
    #     """Checks if the input img prediction class matches the class of the closest NAPath, raising an alarm if they differ.

    #     Args:
    #         rate_actives (float): 
    #         verbos (bool, optional): Defaults to False.

    #     Returns:
    #         tuple the contain a boolean varibale that indicate whether there is an alarm or no, the class of the closest napath and the model prediction of the input img.
    #     """
    #     # get tthe closest NAPath to the input img.
    #     closest_napath, sim, similarity, napath_x, noises = self.get_closest_napath(h_size, self.input, cur_class=cur_class, rate_actives=rate_actives)
        
    #     # get the model class of the input img
    #     x = image_processing(self.input)
    #     with torch.no_grad():
    #         y = self.nn_model.feedforward(x, self.nn_model.af)
    #     x_class = np.argmax(y)
        
    #     # cjeck if the predected class matches to the class of the closest NAPath
    #     alarme = False
    #     if (x_class != closest_napath.classe):
    #         alarme=True
    #         if verbos:
    #             print(f"According to the NN, the input {self.input} is of class {x_class} !!!. But this input should be of class: {napath_x.classe}")
    #     else:
    #         alarme=False
    #         if verbos:
    #             print(f"The input {self.input} is of class {x_class}, and follows its NAPath with a rate of {sim}")
        
    #     return alarme, closest_napath.classe, x_class, similarity, napath_x, noises
    
    # def get_closest_napath(self, h_size, input, cur_class, rate_actives):
    #     """get the closest NAPath to the input img.

    #     Args:
    #         input (str): 
    #         rate_actives (float): the rate of active and inactive nodes in the NAPath

    #     Returns:
    #         the closest NAPath to the input img and the similarity between the saved NAPaths and the NAPath of the new img.
    #     """
        
    #     similarity = []; noises = []
    #     p_old, napath_x = Monitor.calc_napath_similarity(h_size, self.napath_list[0], self.nn_model, input, cur_class=cur_class, rate_actives=rate_actives)
    #     closest_napath = self.napath_list[0]
    #     similarity.append(p_old)
    #     for i in range(1, len(self.napath_list)):
    #         napath = self.napath_list[i]
    #         p_cur, napath_x = Monitor.calc_napath_similarity(h_size, napath, self.nn_model, input, cur_class=cur_class, rate_actives=rate_actives)
    #         noise = Monitor.calc_napath_noise(h_size, self.napath_list[0], self.nn_model, input, cur_class=cur_class, rate_actives=rate_actives)
            
    #         similarity.append(p_cur)
    #         noises.append(noise)

        
    #     #  maximum similarity value
    #     max_similarity = max(similarity)
        
    #     # indices of all NAPaths with the maximum similarity value
    #     max_indices = [i for i, x in enumerate(similarity) if x == max_similarity]
        
    #     # if there's only one NAPath with the maximum similarity value, choose that one
    #     if len(max_indices) == 1:
    #         closest_napath = self.napath_list[max_indices[0]]
    #         p_old = max_similarity
    #         noise = noises[max_indices[0]]
    #     # if there are multiple NAPaths with the maximum similarity value, choose the one with the minimum noise value
    #     else:
    #         min_noise = min([noises[i] for i in max_indices])
    #         min_noise_indices = [i for i in max_indices if noises[i] == min_noise]
    #         closest_napath = self.napath_list[min_noise_indices[0]]
    #         p_old = max_similarity
    #         noise = min_noise
        
    #     return closest_napath, p_old, similarity, napath_x, noises
    
    # @staticmethod
    # def calc_napath_similarity(h_size, napath, nn, input, cur_class, rate_actives):
    #     napath_x = NAPath()
    #     napath_x.get_NAPaths_tab_imgs(nn, h_size, tab_imgs=[input], cur_class=-1, verbos=False)

    #     # Common active and inactive paths (between the training data and the input image)
    #     cmn_act_paths = len(set(napath_x.active_paths).intersection(napath.active_paths))
    #     cmn_inact_paths = len(set(napath_x.inactive_paths).intersection(napath.inactive_paths))
        
    #     # Number of active and inactive paths for train data
    #     act_train_paths = len(napath.active_paths)
    #     inact_train_paths = len(napath.inactive_paths)
        
    #     if act_train_paths == 0:
    #         r_cmn_active=0
    #     else:
    #         r_cmn_active = 1.0 * cmn_act_paths / act_train_paths
    #     if inact_train_paths == 0:
    #         r_cmn_inactive=0
    #     else:
    #         r_cmn_inactive= 1.0 * cmn_inact_paths / inact_train_paths
        
    #     sim = rate_actives * r_cmn_active + (1 - rate_actives) * r_cmn_inactive
    #     sim = float(f"{sim:.3f}")
        
    #     return sim, napath_x   
    
    # @staticmethod
    # def calc_napath_noise(h_size, napath, nn, input, cur_class, rate_actives):
    #     napath_x = NAPath()
    #     napath_x.get_NAPaths_tab_imgs(nn, h_size, tab_imgs=[input], cur_class=-1, verbos=False)
        
    #     # Common active and inactive paths (between the training data and the input image)
    #     cmn_act_paths = len(set(napath_x.active_paths).intersection(napath.active_paths))
    #     cmn_inact_paths = len(set(napath_x.inactive_paths).intersection(napath.inactive_paths))

    #     # Number of active and inactive paths for train data
    #     act_train_paths = len(napath.active_paths)
    #     inact_train_paths = len(napath.inactive_paths)
        
    #     # Number of active and inactive paths for the input image
    #     act_input_paths = len(napath_x.active_paths)
    #     inact_input_paths = len(napath_x.inactive_paths)
        
    #     all_paths = math.prod(h_size)
        
    #     if all_paths == act_train_paths:
    #         active_noise = 0
    #     else:
    #         active_noise = (act_input_paths - cmn_act_paths) / (all_paths - act_train_paths)
            
    #     if all_paths == inact_train_paths:
    #         inactive_noise = 0
    #     else:
    #         inactive_noise = (inact_input_paths - cmn_inact_paths) / (all_paths - inact_train_paths)
        
    #     noise = rate_actives * active_noise + (1-rate_actives) * inactive_noise
    #     noise = float(f"{noise:.3f}")
        
    #     return noise


   
    def send_alarm_napath(self, h_size, cur_class, rate_actives, verbos=False):
        """Checks if the input img prediction class matches the class of the closest NAPath, raising an alarm if they differ.

        Args:
            rate_actives (float): 
            verbos (bool, optional): Defaults to False.

        Returns:
            tuple the contain a boolean varibale that indicate whether there is an alarm or no, the class of the closest napath and the model prediction of the input img.
        """
        # get tthe closest NAPath to the input img.
        closest_napath, sim, similarity, napath_x, noises = self.get_closest_napath(h_size, self.input, cur_class=cur_class, rate_actives=rate_actives)
        
        # get the model class of the input img
        x = image_processing(self.input)
        with torch.no_grad():
            y = self.nn_model.feedforward(x, self.nn_model.af)
        x_class = np.argmax(y)
        
        # cjeck if the predected class matches to the class of the closest NAPath
        alarme = False
        if (x_class != closest_napath.classe):
            alarme=True
            if verbos:
                print(f"According to the NN, the input {self.input} is of class {x_class} !!!. But this input should be of class: {napath_x.classe}")
        else:
            alarme=False
            if verbos:
                print(f"The input {self.input} is of class {x_class}, and follows its NAPath with a rate of {sim}")
        
        return alarme, closest_napath.classe, x_class, similarity, napath_x, noises
    
    def get_closest_napath(self, h_size, input, cur_class, rate_actives):
    
        similarity = []
        noises = []

        
        p_old, napath_x = Monitor.calc_napath_similarity(
            h_size, self.napath_list[0], self.nn_model, input,
            cur_class=cur_class, rate_actives=rate_actives
        )
        noise = Monitor.calc_napath_noise(                   
            h_size, self.napath_list[0], self.nn_model, input,
            cur_class=cur_class, rate_actives=rate_actives
        )
        closest_napath = self.napath_list[0]
        similarity.append(p_old)
        noises.append(noise)                                 

        for i in range(1, len(self.napath_list)):
            napath = self.napath_list[i]

            p_cur, napath_x = Monitor.calc_napath_similarity(
                h_size, napath, self.nn_model, input,      
                cur_class=cur_class, rate_actives=rate_actives
            )
            noise = Monitor.calc_napath_noise(
                h_size, napath, self.nn_model, input,        
                cur_class=cur_class, rate_actives=rate_actives
            )
            similarity.append(p_cur)
            noises.append(noise)

        # maximum similarity value
        max_similarity = max(similarity)
        max_indices = [i for i, x in enumerate(similarity) if x == max_similarity]

        if len(max_indices) == 1:
            closest_napath = self.napath_list[max_indices[0]]
            p_old = max_similarity
            noise = noises[max_indices[0]]
        else:
            min_noise = min([noises[i] for i in max_indices])
            min_noise_indices = [i for i in max_indices if noises[i] == min_noise]
            closest_napath = self.napath_list[min_noise_indices[0]]
            p_old = max_similarity
            noise = min_noise

        return closest_napath, p_old, similarity, napath_x, noises

    
    @staticmethod
    def calc_napath_similarity(h_size, napath, nn, input, cur_class, rate_actives):
        napath_x = NAPath()
        napath_x.get_NAPaths_tab_imgs(nn, h_size, tab_imgs=[input], cur_class=-1, verbos=False)

        # Common active and inactive paths (between the training data and the input image)
        cmn_act_paths = len(set(napath_x.active_paths).intersection(napath.active_paths))
        cmn_inact_paths = len(set(napath_x.inactive_paths).intersection(napath.inactive_paths))
        
        # Number of active and inactive paths for train data
        act_train_paths = len(napath.active_paths)
        inact_train_paths = len(napath.inactive_paths)
        
        if act_train_paths == 0:
            r_cmn_active=0
        else:
            r_cmn_active = 1.0 * cmn_act_paths / act_train_paths
        if inact_train_paths == 0:
            r_cmn_inactive=0
        else:
            r_cmn_inactive= 1.0 * cmn_inact_paths / inact_train_paths
        
        sim = rate_actives * r_cmn_active + (1 - rate_actives) * r_cmn_inactive
        sim = float(f"{sim:.3f}")
        
        return sim, napath_x   
    
    @staticmethod
    def calc_napath_noise(h_size, napath, nn, input, cur_class, rate_actives):
        napath_x = NAPath()
        napath_x.get_NAPaths_tab_imgs(nn, h_size, tab_imgs=[input], cur_class=-1, verbos=False)
        
        # Common active and inactive paths (between the training data and the input image)
        cmn_act_paths = len(set(napath_x.active_paths).intersection(napath.active_paths))
        cmn_inact_paths = len(set(napath_x.inactive_paths).intersection(napath.inactive_paths))

        # Number of active and inactive paths for train data
        act_train_paths = len(napath.active_paths)
        inact_train_paths = len(napath.inactive_paths)
        
        # Number of active and inactive paths for the input image
        act_input_paths = len(napath_x.active_paths)
        inact_input_paths = len(napath_x.inactive_paths)
        
        all_paths = math.prod(h_size)
        
        if all_paths == act_train_paths:
            active_noise = 0
        else:
            active_noise = (act_input_paths - cmn_act_paths) / (all_paths - act_train_paths)
            
        if all_paths == inact_train_paths:
            inactive_noise = 0
        else:
            inactive_noise = (inact_input_paths - cmn_inact_paths) / (all_paths - inact_train_paths)
        
        noise = rate_actives * active_noise + (1-rate_actives) * inactive_noise
        noise = float(f"{noise:.3f}")
        
        return noise
        
############## For NAP Using The Last Layer Only ############## 
    
    def send_NAP_last_layer_alarm(self, h_size, cur_class, rate_actives, verbos=False):
        closest_nap, sim, similarity, nap_x, noises = self.get_closest_nap_last_layer(self.input, h_size, cur_class=cur_class, rate_actives=rate_actives)
        
        # get the predicted class of the input img using the model.
        x = image_processing(self.input)
        with torch.no_grad():
            y = self.nn_model.feedforward(x, self.nn_model.af)
        y = AFs.softmax(y)
        x_class = np.argmax(y)
        
        # check if the predicted class matches the class of the closest NAP.
        alarme = False
        if (x_class != closest_nap.classe):
            alarme = True
            if verbos:
                print(f"The nn_model classifies the input {self.input} as class {x_class}. According to NAP, the class is: {nap_x.classe}.")
        else:
            alarme = False
            if verbos:
                print("The input {self.input} is of class {x_class}, and follows its NAP !!!")
        
        return alarme, closest_nap.classe, x_class, similarity, nap_x, noises
    
    def get_closest_nap_last_layer(self, input, h_size, cur_class, rate_actives):
        similarity = []; noises = []
        p_old, nap_x = Monitor.calc_nap_last_layer_similarity(h_size, self.nap_list[0], self.nn_model, input, cur_class=cur_class, rate_actives=rate_actives)
        noise = Monitor.calc_nap_last_layer_noise(h_size, self.nap_list[0], self.nn_model, input, cur_class=cur_class, rate_actives=rate_actives)
        closest_nap = self.nap_list[0]
        similarity.append(p_old)
        noises.append(noise)
        for i in range(1, len(self.nap_list)):  
            nap = self.nap_list[i]
            # compute the distance between the current nap and the input img.
            p_cur, nap_x = Monitor.calc_nap_last_layer_similarity(h_size, nap, self.nn_model, input, cur_class=cur_class, rate_actives=rate_actives)
            noise = Monitor.calc_nap_last_layer_noise(h_size, nap, self.nn_model, input, cur_class=cur_class, rate_actives=rate_actives)
            similarity.append(p_cur)
            noises.append(noise)
            
        #  maximum similarity value
        max_similarity = max(similarity)
        
        # indices of all NAPs with the maximum similarity value
        max_indices = [i for i, x in enumerate(similarity) if x == max_similarity]
        
        # if there's only one NAP with the maximum similarity value, choose that one
        if len(max_indices) == 1:
            closest_nap = self.nap_list[max_indices[0]]
            p_old = max_similarity
            noise = noises[max_indices[0]]
        # if there are multiple NAPs with the maximum similarity value, choose the one with the minimum noise value
        else:
            min_noise = min([noises[i] for i in max_indices])
            min_noise_indices = [i for i in max_indices if noises[i] == min_noise]
            closest_nap = self.nap_list[min_noise_indices[0]]
            p_old = max_similarity
            noise = min_noise
        return closest_nap, p_old, similarity, nap_x, noises
        
    @staticmethod
    def compare_nap_last_layer(nap1, nap2):
        n1 = nap1.active_nodes[-1]
        n2 = nap2.active_nodes[-1]
        # the intersection of the two active nodes
        commun_actives = len(set(n1).intersection(n2))
        
        n1 = nap1.inactive_nodes[-1]
        n2 = nap2.inactive_nodes[-1]
        # the intersection of the two active nodes
        commun_inactives = len(set(n1).intersection(n2))
        
        return commun_actives, commun_inactives
      
    @staticmethod
    def calc_nap_last_layer_similarity(h_size, nap, nn, input, cur_class, rate_actives):
        
        nap_x = NAP()
        nap_x.get_NAPs_tab_imgs(nn=nn, h_size=h_size,tab_imgs=[input], cur_class=-1, verbos=False)
        
        nb_active_nodes = NAP.calc_nb_nodes(nap.active_nodes[-1], last_layer=True)
        nb_inactive_nodes = NAP.calc_nb_nodes(nap.inactive_nodes[-1], last_layer=True)
        
        cmn_actives, cmn_inactives = Monitor.compare_nap_last_layer(nap, nap_x)
        
        if nb_active_nodes == 0:
            r_cmn_active = 0
        else:
            r_cmn_active = 1.0*cmn_actives/nb_active_nodes
        if nb_inactive_nodes == 0:
            r_cmn_inactive = 0
        else:
            r_cmn_inactive = 1.0*cmn_inactives / nb_inactive_nodes
        
        sim = rate_actives * r_cmn_active + (1 - rate_actives) * r_cmn_inactive
        sim = float(f"{sim:.3f}")
        
        return sim, nap_x
    
    @staticmethod
    def calc_nap_last_layer_noise(h_size, nap, nn, input, cur_class, rate_actives):
        
        nap_x = NAP()
        nap_x.get_NAPs_tab_imgs(nn=nn, h_size=h_size,tab_imgs=[input], cur_class=-1, verbos=False)
        
        # Get active and inactive nodes for the cur_class
        nb_active_nodes = NAP.calc_nb_nodes(nap.active_nodes[-1], last_layer=True)
        nb_inactive_nodes = NAP.calc_nb_nodes(nap.inactive_nodes[-1], last_layer=True)
        
        # Get active and inactive nodes for the input image
        nb_active_nodes_input = NAP.calc_nb_nodes(nap_x.active_nodes[-1], last_layer=True)
        nb_inactive_nodes_input = NAP.calc_nb_nodes(nap_x.inactive_nodes[-1], last_layer=True)
        
        cmn_actives, cmn_inactives = Monitor.compare_nap_last_layer(nap, nap_x)
        
        all_nodes = sum(h_size)
        
        if all_nodes == nb_active_nodes:
            active_noise = 0
        else:
            active_noise = (nb_active_nodes_input - cmn_actives) / (all_nodes - nb_active_nodes)
        
        if all_nodes == nb_inactive_nodes:
            inactive_noise = 0
        else:
            inactive_noise = (nb_inactive_nodes_input - cmn_inactives) / (all_nodes - nb_inactive_nodes)
            
        noise = rate_actives * active_noise + (1-rate_actives) * inactive_noise
        noise = float(f"{noise:.3f}")
        return noise

