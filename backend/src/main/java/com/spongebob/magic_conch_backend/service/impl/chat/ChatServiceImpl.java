package com.spongebob.magic_conch_backend.service.impl.chat;

import com.baomidou.mybatisplus.core.conditions.query.QueryWrapper;
import com.spongebob.magic_conch_backend.entity.ChatMessage;
import com.spongebob.magic_conch_backend.entity.ChatSession;
import com.spongebob.magic_conch_backend.entity.ChatSource;
import com.spongebob.magic_conch_backend.mapper.ChatMessageMapper;
import com.spongebob.magic_conch_backend.mapper.ChatSessionMapper;
import com.spongebob.magic_conch_backend.service.ChatService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;
import org.springframework.transaction.support.TransactionOperations;
import org.springframework.web.client.ResourceAccessException;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestTemplate;

import java.net.SocketTimeoutException;
import java.util.ArrayList;
import java.util.Date;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Service
public class ChatServiceImpl implements ChatService {
    public static final String VISUAL_REF = "slt548-2025-siliconflow-v1::page-0058-visual-01";
    private static final String AGENT_CHAT_URL = "http://127.0.0.1:8000/api/chat";

    @Autowired private RestTemplate restTemplate;
    @Autowired private ChatSessionMapper chatSessionMapper;
    @Autowired private ChatMessageMapper chatMessageMapper;
    @Autowired private TransactionOperations chatWriteTransaction;

    @Override
    public Map<String, Object> callAiForOneReply(String prompt, Long sessionId, Long userId) {
        final ChatSession session;
        if (sessionId == null) {
            session = new ChatSession();
            session.setTitle(prompt.length() > 10 ? prompt.substring(0, 10) + "..." : prompt);
            session.setUserId(userId);
            session.setCreateTime(new Date());
        } else {
            session = chatSessionMapper.selectById(sessionId);
            if (session == null) throw new IllegalArgumentException("Unknown chat session");
        }

        var headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        var priorAgentId = session.getRagflowSessionId();
        var request = new HttpEntity<>(Map.of("question", prompt, "session_id",
                priorAgentId == null ? "" : priorAgentId), headers);
        Map<?, ?> envelope;
        try {
            var response = restTemplate.postForEntity(AGENT_CHAT_URL, request, Map.class);
            envelope = response.getStatusCode().is2xxSuccessful() ? response.getBody() : null;
        } catch (ResourceAccessException e) {
            if (e.getMostSpecificCause() instanceof SocketTimeoutException) {
                throw new AgentReplyException("智能体响应超时，请稍后重试。");
            }
            throw new AgentReplyException("无法连接本地智能体，请确认服务已启动。");
        } catch (RestClientException e) {
            throw new AgentReplyException("智能体请求失败，请稍后重试。");
        }
        if (envelope != null && Integer.valueOf(503).equals(envelope.get("code"))) {
            throw new AgentReplyException("暂时无法连接知识库，请稍后重试。");
        }
        if (envelope == null || !Integer.valueOf(200).equals(envelope.get("code"))
                || !(envelope.get("data") instanceof Map<?, ?> data)
                || !(data.get("answer") instanceof String answer) || answer.isBlank()) {
            throw new AgentReplyException("智能体未返回有效回答，请稍后重试。");
        }

        var sources = workbenchSources(data.get("sources"));
        String agentId = (priorAgentId == null || priorAgentId.isEmpty())
                && data.get("session_id") instanceof String nextId && !nextId.isBlank() ? nextId : null;
        chatWriteTransaction.executeWithoutResult(status -> {
            if (agentId != null) session.setRagflowSessionId(agentId);
            if (sessionId == null) {
                requireOneWrite(chatSessionMapper.insert(session));
            } else if (agentId != null) {
                requireOneWrite(chatSessionMapper.updateById(session));
            }
            requireOneWrite(chatMessageMapper.insert(message(session.getId(), "user", prompt)));
            var reply = message(session.getId(), "assistant", answer);
            if (!sources.isEmpty()) reply.setSources(sources);
            requireOneWrite(chatMessageMapper.insert(reply));
        });

        var result = new HashMap<String, Object>();
        result.put("answer", answer);
        result.put("sessionId", session.getId());
        if (!sources.isEmpty()) result.put("sources", sources);
        return result;
    }

    private static void requireOneWrite(int changedRows) {
        if (changedRows != 1) throw new IllegalStateException("Chat write did not affect one row");
    }

    private static ChatMessage message(Long sessionId, String role, String content) {
        var message = new ChatMessage();
        message.setSessionId(sessionId);
        message.setRole(role);
        message.setContent(content);
        message.setCreateTime(new Date());
        return message;
    }

    private static List<ChatSource> workbenchSources(Object value) {
        var result = new ArrayList<ChatSource>(3);
        if (!(value instanceof List<?> sources)) return result;
        for (Object item : sources) {
            if (item instanceof Map<?, ?> source
                    && source.get("id") instanceof String id
                    && source.get("standardCode") instanceof String standard
                    && source.get("clause") instanceof String clause
                    && source.get("pdfPage") instanceof String page
                    && source.get("excerpt") instanceof String excerpt) {
                String ref = VISUAL_REF.equals(source.get("assetRef")) ? VISUAL_REF : null;
                result.add(new ChatSource(id, standard, clause, page, excerpt, ref));
                if (result.size() == 3) break;
            }
        }
        return result;
    }

    @Override
    public List<ChatSession> getSessionListByUserId(Long userId) {
        return chatSessionMapper.selectList(new QueryWrapper<ChatSession>()
                .eq("user_id", userId).orderByDesc("create_time"));
    }

    @Override
    public List<ChatMessage> getHistoryBySessionId(Long sessionId) {
        return chatMessageMapper.selectList(new QueryWrapper<ChatMessage>()
                .eq("session_id", sessionId).orderByAsc("create_time", "id"));
    }

    @Override
    public void deleteSession(Long sessionId) {
        chatMessageMapper.delete(new QueryWrapper<ChatMessage>().eq("session_id", sessionId));
        chatSessionMapper.deleteById(sessionId);
    }

    public static class AgentReplyException extends RuntimeException {
        private AgentReplyException(String message) {
            super(message);
        }
    }
}
