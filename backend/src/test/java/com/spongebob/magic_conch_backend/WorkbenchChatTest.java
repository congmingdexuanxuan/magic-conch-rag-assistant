package com.spongebob.magic_conch_backend;

import com.spongebob.magic_conch_backend.controller.chat.ChatController;
import com.spongebob.magic_conch_backend.controller.chat.WorkbenchVisualController;
import com.spongebob.magic_conch_backend.config.RestTemplateConfig;
import com.spongebob.magic_conch_backend.entity.ChatMessage;
import com.spongebob.magic_conch_backend.entity.ChatSession;
import com.spongebob.magic_conch_backend.mapper.ChatMessageMapper;
import com.spongebob.magic_conch_backend.mapper.ChatSessionMapper;
import com.spongebob.magic_conch_backend.service.impl.chat.ChatServiceImpl;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.boot.web.client.RestTemplateBuilder;
import org.springframework.http.MediaType;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.test.util.ReflectionTestUtils;
import org.springframework.transaction.support.TransactionOperations;

import java.lang.reflect.Proxy;
import java.net.SocketTimeoutException;
import java.util.ArrayList;
import java.util.List;
import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.requestTo;
import static org.springframework.test.web.client.response.MockRestResponseCreators.*;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

class WorkbenchChatTest {
    private MockRestServiceServer agent;
    private MockMvc mvc;
    private final List<ChatMessage> messages = new ArrayList<>();
    private final List<ChatSession> newSessions = new ArrayList<>();

    @BeforeEach void setup() {
        var client = new RestTemplateConfig().restTemplate(new RestTemplateBuilder());
        agent = MockRestServiceServer.bindTo(client).build();
        var session = new ChatSession();
        session.setId(1L);
        var sessions = (ChatSessionMapper) Proxy.newProxyInstance(getClass().getClassLoader(),
                new Class<?>[]{ChatSessionMapper.class}, (proxy, method, args) -> {
                    if (method.getName().equals("selectById") && args[0].equals(1L)) return session;
                    if (method.getName().equals("updateById") && args[0] == session) return 1;
                    if (method.getName().equals("insert")) {
                        var inserted = (ChatSession) args[0];
                        newSessions.add(inserted);
                        inserted.setId(2L);
                        return 1;
                    }
                    throw new AssertionError(method);
                });
        var mapper = (ChatMessageMapper) Proxy.newProxyInstance(getClass().getClassLoader(),
                new Class<?>[]{ChatMessageMapper.class}, (proxy, method, args) -> switch (method.getName()) {
                    case "insert" -> { messages.add((ChatMessage) args[0]); yield 1; }
                    case "selectList" -> List.copyOf(messages);
                    default -> throw new AssertionError(method);
                });
        var service = new ChatServiceImpl();
        ReflectionTestUtils.setField(service, "restTemplate", client);
        ReflectionTestUtils.setField(service, "chatSessionMapper", sessions);
        ReflectionTestUtils.setField(service, "chatMessageMapper", mapper);
        ReflectionTestUtils.setField(service, "chatWriteTransaction", TransactionOperations.withoutTransaction());
        var controller = new ChatController();
        ReflectionTestUtils.setField(controller, "chatService", service);
        mvc = MockMvcBuilders.standaloneSetup(controller, new WorkbenchVisualController(client)).build();
    }

    @Test void agentFailureIsNotStoredOrReturnedAsAssistantAnswer() throws Exception {
        agent.expect(requestTo("http://127.0.0.1:8000/api/chat")).andRespond(withSuccess(
                "{\"code\":500,\"msg\":\"private upstream details\",\"data\":null}", MediaType.APPLICATION_JSON));
        mvc.perform(get("/chat/generate").param("prompt", "question").param("sessionId", "1").param("userId", "2"))
                .andExpect(jsonPath("$.code").value(999)).andExpect(jsonPath("$.data.answer").doesNotExist());
        assertThat(messages).isEmpty();
    }

    @Test void unavailableKnowledgeBaseLeavesNoNewSessionOrMessages() throws Exception {
        agent.expect(requestTo("http://127.0.0.1:8000/api/chat")).andRespond(withSuccess(
                "{\"code\":503,\"msg\":\"private upstream details\",\"data\":null}", MediaType.APPLICATION_JSON));
        mvc.perform(get("/chat/generate").param("prompt", "question").param("userId", "2"))
                .andExpect(jsonPath("$.code").value(999))
                .andExpect(jsonPath("$.msg").value("暂时无法连接知识库，请稍后重试。"));
        assertThat(newSessions).isEmpty();
        assertThat(messages).isEmpty();
    }

    @Test void timeoutIsDistinguishedWithoutExposingTransportDetails() throws Exception {
        agent.expect(requestTo("http://127.0.0.1:8000/api/chat"))
                .andRespond(request -> { throw new SocketTimeoutException("private upstream details"); });
        mvc.perform(get("/chat/generate").param("prompt", "question").param("sessionId", "1").param("userId", "2"))
                .andExpect(jsonPath("$.code").value(999))
                .andExpect(jsonPath("$.msg").value(org.hamcrest.Matchers.containsString("超时")))
                .andExpect(jsonPath("$.msg").value(org.hamcrest.Matchers.not(org.hamcrest.Matchers.containsString("private"))));
        assertThat(messages).isEmpty();
    }

    @Test void successfulNewChatPersistsTheOwnerAndBothTurns() throws Exception {
        agent.expect(requestTo("http://127.0.0.1:8000/api/chat")).andRespond(request -> {
            assertThat(newSessions).isEmpty();
            assertThat(messages).isEmpty();
            return withSuccess("{\"code\":200,\"data\":{\"answer\":\"answer\",\"session_id\":\"next\"}}",
                    MediaType.APPLICATION_JSON).createResponse(request);
        });
        mvc.perform(get("/chat/generate").param("prompt", "question").param("userId", "19"))
                .andExpect(jsonPath("$.data.sessionId").value(2));
        assertThat(newSessions).singleElement().satisfies(session -> {
            assertThat(session.getUserId()).isEqualTo(19L);
            assertThat(session.getRagflowSessionId()).isEqualTo("next");
        });
        assertThat(messages).extracting(ChatMessage::getContent).containsExactly("question", "answer");
        assertThat(messages).allMatch(message -> message.getSessionId().equals(2L));
    }

    @Test void evidenceIsBoundedAndExposedWithTheReply() throws Exception {
        String source = "{\"id\":\"source\",\"standardCode\":\"SL/T 548\",\"clause\":\"5.8\",\"pdfPage\":\"58\",\"excerpt\":\"sample\",\"extra\":\"private\"}";
        agent.expect(requestTo("http://127.0.0.1:8000/api/chat")).andRespond(withSuccess(
                "{\"code\":200,\"data\":{\"answer\":\"answer\",\"session_id\":\"\",\"sources\":[" + String.join(",", source, source, source, source) + "]}}", MediaType.APPLICATION_JSON));
        mvc.perform(get("/chat/generate").param("prompt", "question").param("sessionId", "1").param("userId", "2"))
                .andExpect(jsonPath("$.data.answer").value("answer"))
                .andExpect(jsonPath("$.data.sessionId").value(1))
                .andExpect(jsonPath("$.data.sources.length()").value(3))
                .andExpect(jsonPath("$.data.sources[0].extra").doesNotExist());
        assertThat(messages).hasSize(2);
        mvc.perform(get("/chat/history").param("sessionId", "1"))
                .andExpect(jsonPath("$.data[0].sources").doesNotExist())
                .andExpect(jsonPath("$.data[1].sources[0].pdfPage").value("58"));
    }

    @Test void visualAcceptsOnlyKnownLoopbackAsset() throws Exception {
        mvc.perform(get("/chat/visual").header("Host", "localhost:8080").param("assetRef", "../image.png"))
                .andExpect(status().isNotFound());
        mvc.perform(get("/chat/visual").header("Host", "foreign.example")
                        .param("assetRef", "slt548-2025-siliconflow-v1::page-0058-visual-01"))
                .andExpect(status().isForbidden());
        mvc.perform(get("/chat/visual").header("Host", "localhost")
                        .param("assetRef", "slt548-2025-siliconflow-v1::page-0058-visual-01")
                        .with(request -> { request.setRemoteAddr("192.0.2.1"); return request; }))
                .andExpect(status().isForbidden());
    }

    @Test void validVisualProxiesBytesButRejectsUnsafeMedia() throws Exception {
        byte[] png = {(byte) 0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1};
        String ref = "slt548-2025-siliconflow-v1::page-0058-visual-01";
        agent.expect(requestTo(
                        "http://127.0.0.1:8000/api/workbench/visual?assetRef=" + ref))
                .andRespond(withSuccess(png, MediaType.IMAGE_PNG));
        agent.expect(requestTo("http://127.0.0.1:8000/api/workbench/visual?assetRef=" + ref))
                .andRespond(withSuccess("<svg/>", MediaType.valueOf("image/svg+xml")));
        agent.expect(requestTo("http://127.0.0.1:8000/api/workbench/visual?assetRef=" + ref))
                .andRespond(withSuccess(png, MediaType.IMAGE_PNG).header("Content-Length", "5242881"));
        mvc.perform(get("/chat/visual").header("Host", "localhost:8080").param("assetRef", ref))
                .andExpect(status().isOk()).andExpect(content().contentType(MediaType.IMAGE_PNG))
                .andExpect(content().bytes(png));
        mvc.perform(get("/chat/visual").header("Host", "localhost:8080").param("assetRef", ref))
                .andExpect(status().isBadGateway());
        mvc.perform(get("/chat/visual").header("Host", "localhost:8080").param("assetRef", ref))
                .andExpect(status().isBadGateway());
        mvc.perform(get("/chat/visual").header("Host", "localhost:8080").header("Forwarded", "for=127.0.0.1")
                .param("assetRef", ref)).andExpect(status().isForbidden());
        agent.verify();
    }
}
